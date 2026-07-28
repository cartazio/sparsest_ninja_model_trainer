{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FunctionalDependencies #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE TypeFamilies #-}

-- Semantic sketch, deliberately more Haskell than Rust.
--
-- "Dense" is absent.  Rowed, Columned, and Permuted say what the layout does.

module LessSludge.Layout.HaskellFlavor where

import Data.Kind (Type)
import GHC.TypeNats (Nat)

data Vec (n :: Nat) a
data Shape (n :: Nat)

newtype Index (n :: Nat) = Index (Vec n Int)

data Rowed (n :: Nat) = Rowed !(Shape n)
data Columned (n :: Nat) = Columned !(Shape n)

-- `p` names the coordinates from innermost to outermost.
-- Construction requires evidence that `p` is a permutation of [0 .. n-1].
data Permuted (p :: [Nat]) (n :: Nat) where
  Permuted :: Permutation p n => Shape n -> Permuted p n

class Permutation (p :: [Nat]) (n :: Nat)

class Layout layout rank | layout -> rank where
  type Address layout :: Type
  type Logical layout :: Type

  logicalShape :: layout -> Shape rank
  logicalForm  :: layout -> Logical layout

  toAddress    :: layout -> Index rank -> Maybe (Address layout)
  toIndex      :: layout -> Address layout -> Index rank
  nextAddress  :: layout -> Address layout -> Maybe (Address layout)

-- Cropping is ordinary composition.  There is no PaddedDense species.
data Padded layout (rank :: Nat) =
  Padded
    { physicalLayout :: !layout
    , visibleShape   :: !(Shape rank)
    }

data Tiled layout (rank :: Nat) = Tiled !layout

data Nest outer inner (rank :: Nat) =
  Nest
    { outerLayout :: !outer
    , innerLayout :: !(Tiled inner rank)
    }

-- A representation-owned proof that one manifest tile exists.
--
-- It names the tile in layout terms.  It is not a pointer, allocation view,
-- affine-run descriptor, or tuple of unrelated integers.
data TileHandle layout (tileShape :: [Nat]) where
  TileHandle ::
    { tileOrigin :: !(Address layout)
    } ->
    TileHandle layout tileShape

-- Resolving a handle gives the kernel one shaped capability.  Pointer and
-- stride details, if any, are private to this capability.
data ReadTile  (tileShape :: [Nat]) a
data WriteTile (tileShape :: [Nat]) a

withReadTile
  :: Array layout a
  -> TileHandle layout tileShape
  -> (ReadTile tileShape a -> result)
  -> result

withWriteTile
  :: Array layout a
  -> TileHandle layout tileShape
  -> (WriteTile tileShape a -> result)
  -> result

data Array layout a

-- The entire tile capabilities cross the kernel boundary.  The caller does
-- not explode them into eight raw pointers plus lengths and strides.
qk6x16
  :: Vec 8 (ReadTile '[16, 6] Float)
  -> Vec 8 (ReadTile '[16, 16] Float)
  -> Float
  -> WriteTile '[6, 16] Float
  -> IO ()

pv6x16
  :: Vec sourceTiles (ReadTile '[6, 16] Float)
  -> Vec sourceTiles (ReadTile '[16, 16] Float)
  -> WriteTile '[6, 16] Float
  -> IO ()
