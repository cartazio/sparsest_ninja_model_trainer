//! Exact dirty-block propagation for cached prime-chunk attention.

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChangeSet {
    tokens: usize,
    words: Vec<u64>,
}

impl ChangeSet {
    pub fn empty(tokens: usize) -> Self {
        Self {
            tokens,
            words: vec![0; tokens.div_ceil(64)],
        }
    }

    pub fn singleton(tokens: usize, token: usize) -> Self {
        let mut result = Self::empty(tokens);
        result.insert(token);
        result
    }

    pub fn insert(&mut self, token: usize) {
        assert!(token < self.tokens);
        self.words[token / 64] |= 1u64 << (token % 64);
    }

    pub fn insert_range(&mut self, start: usize, end: usize) {
        assert!(start <= end && end <= self.tokens);
        for token in start..end {
            self.insert(token);
        }
    }

    pub fn contains(&self, token: usize) -> bool {
        assert!(token < self.tokens);
        self.words[token / 64] & (1u64 << (token % 64)) != 0
    }

    pub fn len(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|word| *word == 0)
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let tokens = self.tokens;
        self.words
            .iter()
            .enumerate()
            .flat_map(move |(word_index, &word)| {
                (0..64).filter_map(move |bit| {
                    let token = word_index * 64 + bit;
                    (token < tokens && word & (1u64 << bit) != 0).then_some(token)
                })
            })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CachePolicy {
    Causal,
    RollingBidirectional,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockTask {
    pub block: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub query_start: usize,
    pub query_end: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerChangePlan {
    pub width: usize,
    pub tasks: Vec<BlockTask>,
    pub output_changes: ChangeSet,
    cache_stamp: Option<CacheStamp>,
}

/// Everything that can make cached activations semantically stale.
///
/// `model_revision` must advance after an optimizer update. `sequence_revision`
/// must advance when any already-revealed input token changes or a cache is
/// reused for another training example. Merely revealing the next token does
/// not change either revision; that is represented by a `ChangeSet`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheIdentity {
    pub model_revision: u64,
    pub sequence_revision: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CacheStamp {
    identity: CacheIdentity,
    revealed_tokens: usize,
    generation: u64,
}

#[derive(Clone, Debug)]
pub struct BlockSlot<T> {
    token_start: usize,
    token_end: usize,
    valid_prefix: usize,
    values: Vec<T>,
}

impl<T> BlockSlot<T> {
    pub fn token_start(&self) -> usize {
        self.token_start
    }

    pub fn token_end(&self) -> usize {
        self.token_end
    }

    pub fn valid_prefix(&self) -> usize {
        self.valid_prefix
    }

    fn publish(&mut self, query_start: usize, rows: &[T])
    where
        T: Clone,
    {
        assert_eq!(query_start, self.valid_prefix);
        let query_end = query_start + rows.len();
        assert!(query_end <= self.token_end);
        let local_start = query_start - self.token_start;
        self.values[local_start..local_start + rows.len()].clone_from_slice(rows);
        self.valid_prefix = query_end;
    }
}

/// Preallocated, block-partitioned storage. Publication is capability-checked
/// by cache generation; no raw physical padding or mutable slot escapes.
#[derive(Clone, Debug)]
pub struct LayerBlockCache<T> {
    tokens: usize,
    width: usize,
    identity: Option<CacheIdentity>,
    revealed_tokens: usize,
    generation: u64,
    blocks: Vec<BlockSlot<T>>,
}

impl<T> LayerBlockCache<T> {
    pub fn new_with(tokens: usize, width: usize, mut initialize: impl FnMut(usize) -> T) -> Self {
        assert!(width > 0);
        let blocks = (0..tokens.div_ceil(width))
            .map(|block| {
                let token_start = block * width;
                let token_end = (token_start + width).min(tokens);
                BlockSlot {
                    token_start,
                    token_end,
                    valid_prefix: token_start,
                    values: (token_start..token_end).map(&mut initialize).collect(),
                }
            })
            .collect();
        Self {
            tokens,
            width,
            identity: None,
            revealed_tokens: 0,
            generation: 0,
            blocks,
        }
    }

    pub fn block(&self, block: usize) -> &BlockSlot<T> {
        &self.blocks[block]
    }

    /// Only the contiguous valid logical prefix is readable. Physical padding
    /// and unrevealed or invalidated rows never cross this API boundary.
    pub fn valid_block_values(&self, block: usize) -> &[T] {
        let block = &self.blocks[block];
        let valid_end = block.valid_prefix.min(self.revealed_tokens);
        &block.values[..valid_end.saturating_sub(block.token_start)]
    }

    pub fn prepare(&mut self, identity: CacheIdentity, revealed_tokens: usize) {
        assert!(revealed_tokens <= self.tokens);
        let changed = self.identity != Some(identity) || self.revealed_tokens != revealed_tokens;
        if changed {
            self.generation = self
                .generation
                .checked_add(1)
                .expect("cache generation exhausted");
        }
        if self.identity != Some(identity) {
            for block in &mut self.blocks {
                block.valid_prefix = block.token_start;
            }
            self.identity = Some(identity);
        } else if revealed_tokens < self.revealed_tokens {
            for block in &mut self.blocks {
                block.valid_prefix = block
                    .valid_prefix
                    .min(revealed_tokens.max(block.token_start));
            }
        }
        self.revealed_tokens = revealed_tokens;
    }

    /// Merge semantic input changes with cold/missing cache regions.
    pub fn plan(&self, input_changes: &ChangeSet, policy: CachePolicy) -> LayerChangePlan {
        assert_eq!(input_changes.tokens, self.tokens);
        let identity = self
            .identity
            .expect("prepare cache identity before planning");
        let mut plan = plan_layer(input_changes, self.revealed_tokens, self.width, policy);
        let active_blocks = self.revealed_tokens.div_ceil(self.width);
        for block_index in 0..active_blocks {
            let block = &self.blocks[block_index];
            let required_end = block.token_end.min(self.revealed_tokens);
            if block.valid_prefix >= required_end {
                continue;
            }
            let missing_start = match policy {
                CachePolicy::Causal => block.valid_prefix,
                CachePolicy::RollingBidirectional => block.token_start,
            };
            match plan.tasks.iter_mut().find(|task| task.block == block_index) {
                Some(task) => task.query_start = task.query_start.min(missing_start),
                None => plan.tasks.push(BlockTask {
                    block: block_index,
                    token_start: block.token_start,
                    token_end: required_end,
                    query_start: missing_start,
                    query_end: required_end,
                }),
            }
            plan.output_changes
                .insert_range(missing_start, required_end);
        }
        plan.tasks.sort_unstable_by_key(|task| task.block);
        plan.cache_stamp = Some(CacheStamp {
            identity,
            revealed_tokens: self.revealed_tokens,
            generation: self.generation,
        });
        plan
    }

    fn stamp(&self) -> CacheStamp {
        CacheStamp {
            identity: self.identity.expect("cache identity is not prepared"),
            revealed_tokens: self.revealed_tokens,
            generation: self.generation,
        }
    }

    /// Establish each worker's exact publication frontier before dispatch.
    pub fn invalidate(&mut self, plan: &LayerChangePlan) {
        assert_eq!(plan.width, self.width);
        assert_eq!(
            plan.cache_stamp,
            Some(self.stamp()),
            "stale cache plan cannot invalidate a newer cache generation"
        );
        for task in &plan.tasks {
            let block = &mut self.blocks[task.block];
            assert_eq!(task.token_start, block.token_start);
            assert!(task.query_end <= block.token_end);
            block.valid_prefix = block.valid_prefix.min(task.query_start);
        }
    }

    /// Publish one planned block result. The plan stamp is checked again so a
    /// result cannot cross an identity/reveal change after dispatch.
    pub fn publish(&mut self, plan: &LayerChangePlan, block_index: usize, rows: &[T])
    where
        T: Clone,
    {
        assert_eq!(
            plan.cache_stamp,
            Some(self.stamp()),
            "stale worker result cannot publish into a newer cache generation"
        );
        let task = plan
            .tasks
            .iter()
            .find(|task| task.block == block_index)
            .expect("publication block is absent from its plan");
        assert_eq!(rows.len(), task.query_end - task.query_start);
        assert!(task.query_end <= self.revealed_tokens);
        self.blocks[block_index].publish(task.query_start, rows);
    }
}

pub fn plan_layer(
    input_changes: &ChangeSet,
    revealed_tokens: usize,
    width: usize,
    policy: CachePolicy,
) -> LayerChangePlan {
    assert!(revealed_tokens <= input_changes.tokens);
    assert!(width > 0);
    let blocks = revealed_tokens.div_ceil(width);
    let mut first_dirty = vec![None::<usize>; blocks];
    for token in input_changes
        .iter()
        .take_while(|token| *token < revealed_tokens)
    {
        let block = token / width;
        first_dirty[block] = Some(first_dirty[block].map_or(token, |first| first.min(token)));
    }

    let mut output_changes = ChangeSet::empty(input_changes.tokens);
    let mut tasks = Vec::new();
    for (block, dirty) in first_dirty.into_iter().enumerate() {
        let Some(dirty) = dirty else {
            continue;
        };
        let token_start = block * width;
        let token_end = (token_start + width).min(revealed_tokens);
        let query_start = match policy {
            CachePolicy::Causal => dirty,
            CachePolicy::RollingBidirectional => token_start,
        };
        output_changes.insert_range(query_start, token_end);
        tasks.push(BlockTask {
            block,
            token_start,
            token_end,
            query_start,
            query_end: token_end,
        });
    }
    LayerChangePlan {
        width,
        tasks,
        output_changes,
        cache_stamp: None,
    }
}

pub fn plan_stack(
    initial_changes: ChangeSet,
    revealed_tokens: usize,
    widths: impl IntoIterator<Item = usize>,
    policy: CachePolicy,
) -> Vec<LayerChangePlan> {
    let mut changes = initial_changes;
    widths
        .into_iter()
        .map(|width| {
            let plan = plan_layer(&changes, revealed_tokens, width, policy);
            changes = plan.output_changes.clone();
            plan
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dependency_oracle(
        input_changes: &ChangeSet,
        revealed_tokens: usize,
        width: usize,
        policy: CachePolicy,
    ) -> ChangeSet {
        let mut output = ChangeSet::empty(input_changes.tokens);
        for query in 0..revealed_tokens {
            let block_start = query / width * width;
            let source_end = match policy {
                CachePolicy::Causal => query + 1,
                CachePolicy::RollingBidirectional => (block_start + width).min(revealed_tokens),
            };
            if (block_start..source_end).any(|source| input_changes.contains(source)) {
                output.insert(query);
            }
        }
        output
    }

    #[test]
    fn causal_append_remains_one_query_per_layer() {
        let plans = plan_stack(
            ChangeSet::singleton(1024, 1023),
            1024,
            [29, 37, 53, 71, 89].into_iter().cycle().take(71),
            CachePolicy::Causal,
        );
        assert!(plans.iter().all(|plan| plan.output_changes.len() == 1));
        assert!(plans
            .iter()
            .all(|plan| plan.tasks.len() == 1 && plan.tasks[0].query_start == 1023));
    }

    #[test]
    fn rolling_append_expands_only_through_intersecting_blocks() {
        let plans = plan_stack(
            ChangeSet::singleton(1024, 1023),
            1024,
            [29, 37, 53, 71, 89].into_iter().cycle().take(71),
            CachePolicy::RollingBidirectional,
        );
        for (layer, expected) in [(0, 9), (4, 134), (9, 312), (19, 668), (39, 1024)] {
            assert_eq!(plans[layer].output_changes.len(), expected, "layer {layer}");
        }
        assert_eq!(plans[70].output_changes.len(), 1024);
    }

    #[test]
    fn disjoint_changes_schedule_disjoint_blocks_without_interval_overreach() {
        let mut changes = ChangeSet::empty(128);
        changes.insert(3);
        changes.insert(100);
        let plan = plan_layer(&changes, 128, 29, CachePolicy::RollingBidirectional);
        assert_eq!(plan.tasks.len(), 2);
        assert_eq!(plan.tasks[0].block, 0);
        assert_eq!(plan.tasks[1].block, 3);
        assert!(plan.output_changes.contains(0));
        assert!(plan.output_changes.contains(115));
        assert!(!plan.output_changes.contains(58));
    }

    #[test]
    fn causal_edit_invalidates_only_later_queries_in_its_block() {
        let plan = plan_layer(&ChangeSet::singleton(64, 7), 64, 29, CachePolicy::Causal);
        assert_eq!(plan.tasks[0].query_start, 7);
        assert_eq!(plan.tasks[0].query_end, 29);
        assert_eq!(plan.output_changes.len(), 22);
        assert!(!plan.output_changes.contains(6));
        assert!(plan.output_changes.contains(28));
        assert!(!plan.output_changes.contains(29));
    }

    #[test]
    fn cold_cache_schedules_every_revealed_query_then_publishes_without_holes() {
        let mut cache = LayerBlockCache::new_with(64, 29, |_| 0usize);
        cache.prepare(
            CacheIdentity {
                model_revision: 3,
                sequence_revision: 8,
            },
            37,
        );
        let plan = cache.plan(&ChangeSet::empty(64), CachePolicy::Causal);
        assert_eq!(plan.tasks.len(), 2);
        assert_eq!(
            (plan.tasks[0].query_start, plan.tasks[0].query_end),
            (0, 29)
        );
        assert_eq!(
            (plan.tasks[1].query_start, plan.tasks[1].query_end),
            (29, 37)
        );
        cache.invalidate(&plan);
        for task in plan.tasks.clone() {
            let rows: Vec<_> = (task.query_start..task.query_end).collect();
            cache.publish(&plan, task.block, &rows);
        }
        assert_eq!(cache.block(0).valid_prefix(), 29);
        assert_eq!(cache.block(1).valid_prefix(), 37);
        assert!(cache
            .plan(&ChangeSet::empty(64), CachePolicy::Causal)
            .tasks
            .is_empty());
    }

    #[test]
    fn identity_change_invalidates_old_model_and_sequence_values() {
        let mut cache = LayerBlockCache::new_with(64, 29, |_| 0usize);
        let first = CacheIdentity {
            model_revision: 4,
            sequence_revision: 11,
        };
        cache.prepare(first, 20);
        let cold = cache.plan(&ChangeSet::empty(64), CachePolicy::Causal);
        cache.invalidate(&cold);
        cache.publish(&cold, 0, &(0..20).collect::<Vec<_>>());
        assert!(cache
            .plan(&ChangeSet::empty(64), CachePolicy::Causal)
            .tasks
            .is_empty());

        cache.prepare(
            CacheIdentity {
                model_revision: 5,
                ..first
            },
            20,
        );
        let stale = cache.plan(&ChangeSet::empty(64), CachePolicy::Causal);
        assert_eq!(stale.tasks.len(), 1);
        assert_eq!(stale.tasks[0].query_start, 0);
    }

    #[test]
    fn rolling_partial_block_reveal_recomputes_the_whole_active_block() {
        let mut cache = LayerBlockCache::new_with(64, 29, |_| 0usize);
        let identity = CacheIdentity {
            model_revision: 1,
            sequence_revision: 2,
        };
        cache.prepare(identity, 7);
        let initial = cache.plan(&ChangeSet::empty(64), CachePolicy::RollingBidirectional);
        cache.invalidate(&initial);
        cache.publish(&initial, 0, &(0..7).collect::<Vec<_>>());

        cache.prepare(identity, 8);
        let append = cache.plan(
            &ChangeSet::singleton(64, 7),
            CachePolicy::RollingBidirectional,
        );
        assert_eq!(append.tasks.len(), 1);
        assert_eq!(
            (append.tasks[0].query_start, append.tasks[0].query_end),
            (0, 8)
        );
        assert_eq!(append.output_changes.len(), 8);
    }

    #[test]
    #[should_panic]
    fn stale_plan_cannot_publish_across_identity_change() {
        let mut cache = LayerBlockCache::new_with(29, 29, |_| 0usize);
        let old = CacheIdentity {
            model_revision: 1,
            sequence_revision: 1,
        };
        cache.prepare(old, 8);
        let stale = cache.plan(&ChangeSet::empty(29), CachePolicy::RollingBidirectional);
        cache.prepare(
            CacheIdentity {
                model_revision: 2,
                ..old
            },
            8,
        );
        cache.publish(&stale, 0, &[0xBAD; 8]);
    }

    #[test]
    #[should_panic]
    fn stale_plan_cannot_invalidate_across_reveal_growth() {
        let mut cache = LayerBlockCache::new_with(29, 29, |_| 0usize);
        let identity = CacheIdentity {
            model_revision: 1,
            sequence_revision: 1,
        };
        cache.prepare(identity, 7);
        let stale = cache.plan(&ChangeSet::empty(29), CachePolicy::Causal);
        cache.prepare(identity, 8);
        cache.invalidate(&stale);
    }

    #[test]
    fn physical_padding_and_unrevealed_rows_are_not_readable() {
        let mut cache = LayerBlockCache::new_with(29, 29, |token| token);
        cache.prepare(
            CacheIdentity {
                model_revision: 1,
                sequence_revision: 1,
            },
            8,
        );
        assert!(cache.valid_block_values(0).is_empty());
        let plan = cache.plan(&ChangeSet::empty(29), CachePolicy::Causal);
        cache.invalidate(&plan);
        cache.publish(&plan, 0, &(0..8).collect::<Vec<_>>());
        assert_eq!(cache.valid_block_values(0), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn planner_matches_brute_force_dependency_relation_exhaustively() {
        for tokens in 1..=130 {
            for width in [29, 37, 53, 71, 89] {
                for policy in [CachePolicy::Causal, CachePolicy::RollingBidirectional] {
                    for dirty in 0..tokens {
                        let changes = ChangeSet::singleton(tokens, dirty);
                        let actual = plan_layer(&changes, tokens, width, policy).output_changes;
                        let expected = dependency_oracle(&changes, tokens, width, policy);
                        assert_eq!(
                            actual, expected,
                            "T={tokens} P={width} policy={policy:?} dirty={dirty}"
                        );
                    }

                    let mut sparse = ChangeSet::empty(tokens);
                    for dirty in (0..tokens).step_by(17) {
                        sparse.insert(dirty);
                    }
                    let plan = plan_layer(&sparse, tokens, width, policy);
                    assert_eq!(
                        plan.output_changes,
                        dependency_oracle(&sparse, tokens, width, policy),
                        "sparse T={tokens} P={width} policy={policy:?}"
                    );
                    for pair in plan.tasks.windows(2) {
                        assert!(pair[0].token_end <= pair[1].token_start);
                    }
                }
            }
        }
    }
}
