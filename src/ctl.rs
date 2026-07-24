//! ctl — std-only Unix-domain-socket control plane for long detached runs.
//!
//! Motivation (Carter, 2026-07-18): sandbox tool calls are hard-capped (~5 min) while
//! runs are detached via setsid; we need "gimme a snapshot on the next loop" without
//! killing the process, plus an exact dataset trace for lineage/attribution.
//!
//! Protocol: one command byte per connection (trailing bytes ignored):
//!   b's'  snapshot  — training loop appends a snapshot block to <log-stem>.snap and
//!                     replies "OK snap step=N\n" on the stream.
//!   b't'  trace     — flush the dataset trace to disk now; replies "OK trace n=N\n".
//!   b'q'  quit      — graceful: finish current step, flush trace + FINAL, exit 0.
//!   anything else   — replies "ERR\n".
//!
//! Non-blocking accept polled once per optimizer step: zero cost when idle
//! (one accept4(EAGAIN) syscall). No signals, no threads, no dependencies.
//!
//! Dataset trace: every sampled training window start offset (u64 LE) in order, one
//! per (step, batch-slot). With (corpus digest, seed, t, batch) recorded in the .meta
//! sidecar this is a complete, replayable data lineage: which bytes fed which step —
//! and therefore which structural events. Client example (python3):
//!   import socket; s=socket.socket(socket.AF_UNIX); s.connect(p)
//!   s.sendall(b's'); print(s.recv(64))

#[cfg(unix)]
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixListener;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmd {
    Snapshot,
    FlushTrace,
    Quit,
}

pub struct Ctl {
    #[cfg(unix)]
    listener: UnixListener,
    pub path: String,
}

impl Ctl {
    #[cfg(unix)]
    pub fn try_bind(path: &str) -> std::io::Result<Ctl> {
        use std::os::unix::fs::FileTypeExt;
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_socket() => std::fs::remove_file(path)?,
            Ok(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "control path exists and is not a Unix socket",
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let listener = UnixListener::bind(path)?;
        listener.set_nonblocking(true)?;
        Ok(Ctl {
            listener,
            path: path.to_string(),
        })
    }

    /// Bind (unlinking any stale socket). Returns None (with a warning) rather than
    /// panicking: the control plane is an observer and must never kill a run.
    pub fn bind(path: &str) -> Option<Ctl> {
        #[cfg(not(unix))]
        {
            println!("# ctl: Unix sockets are unavailable; control plane disabled");
            let _ = path;
            return None;
        }
        #[cfg(unix)]
        match Ctl::try_bind(path) {
            Ok(ctl) => {
                println!("# ctl: listening on {path}");
                Some(ctl)
            }
            Err(e) => {
                println!("# ctl: bind {path} failed ({e}); control plane disabled");
                None
            }
        }
    }

    /// Poll pending connections; execute `reply` for each decoded command so the
    /// caller can answer after acting. Never blocks.
    #[cfg(unix)]
    pub fn poll(&self, mut on_cmd: impl FnMut(Cmd) -> String) {
        loop {
            match self.listener.accept() {
                Ok((mut stream, _)) => {
                    let mut b = [0u8; 1];
                    // Peer may be slow to write its single byte; give it one brief
                    // blocking read with a short timeout rather than spinning.
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(200)));
                    let reply = match stream.read(&mut b) {
                        Ok(1) => decode_command(b[0])
                            .map(&mut on_cmd)
                            .unwrap_or_else(|| "ERR\n".to_string()),
                        _ => "ERR\n".to_string(),
                    };
                    let _ = stream.write_all(reply.as_bytes());
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
    }

    #[cfg(not(unix))]
    pub fn poll(&self, _on_cmd: impl FnMut(Cmd) -> String) {}
}

#[inline]
pub fn decode_command(byte: u8) -> Option<Cmd> {
    match byte {
        b's' => Some(Cmd::Snapshot),
        b't' => Some(Cmd::FlushTrace),
        b'q' => Some(Cmd::Quit),
        _ => None,
    }
}

impl Drop for Ctl {
    fn drop(&mut self) {
        #[cfg(unix)]
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Append-only dataset trace: window start offsets in sampling order.
pub struct Trace {
    pub starts: Vec<u64>,
    flushed: usize,
    file: std::fs::File,
}

impl Trace {
    pub fn new(
        path: &str,
        corpus_digest: &str,
        seed: u64,
        t: usize,
        batch: usize,
    ) -> std::io::Result<Trace> {
        let meta = format!(
            "corpus_digest={corpus_digest}\nseed={seed}\nwindow_t={t}\nbatch={batch}\n\
             format=u64le window start offsets, one per (step,batch-slot), sampling order\n"
        );
        std::fs::write(format!("{path}.meta"), meta)?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Trace {
            starts: Vec::new(),
            flushed: 0,
            file,
        })
    }

    #[inline]
    pub fn record(&mut self, start: usize) {
        self.starts.push(start as u64);
    }

    /// Append unflushed entries (atomic-enough: single append write of the delta).
    pub fn flush(&mut self) -> std::io::Result<usize> {
        if self.flushed < self.starts.len() {
            use std::io::Write as _;
            let delta = &self.starts[self.flushed..];
            let mut buf = Vec::with_capacity(delta.len() * 8);
            for &s in delta {
                buf.extend_from_slice(&s.to_le_bytes());
            }
            self.file.write_all(&buf)?;
            self.file.flush()?;
            self.flushed = self.starts.len();
        }
        Ok(self.flushed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::io::{Read, Write};
    #[cfg(unix)]
    use std::os::unix::net::UnixStream;

    #[test]
    fn command_decoder_is_total_over_protocol_bytes() {
        assert_eq!(decode_command(b's'), Some(Cmd::Snapshot));
        assert_eq!(decode_command(b't'), Some(Cmd::FlushTrace));
        assert_eq!(decode_command(b'q'), Some(Cmd::Quit));
        assert_eq!(decode_command(0), None);
        assert_eq!(decode_command(b'x'), None);
    }

    #[cfg(unix)]
    #[test]
    fn bind_never_deletes_a_non_socket_path() {
        let path = std::env::temp_dir().join(format!(
            "sparse_cml_ctl_regular_file_{}",
            std::process::id()
        ));
        std::fs::write(&path, b"keep me").unwrap();
        let err = match Ctl::try_bind(&path.to_string_lossy()) {
            Ok(_) => panic!("regular file was replaced by a socket"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&path).unwrap(), b"keep me");
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn ctl_snapshot_roundtrip_and_trace_flush() {
        let root = std::env::temp_dir();
        let unique = format!("sparse_cml_ctl_test_{}", std::process::id());
        let sock = root.join(format!("{unique}.sock"));
        let sock_s = sock.to_string_lossy().into_owned();
        let ctl = match Ctl::try_bind(&sock_s) {
            Ok(ctl) => ctl,
            // Some sandboxes prohibit AF_UNIX regardless of writable path. The pure
            // protocol test above still runs; do not misreport a kernel policy as a
            // control-plane logic failure.
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return,
            Err(e) => panic!("bind {sock_s}: {e}"),
        };
        let mut cli = UnixStream::connect(&sock).expect("connect");
        cli.write_all(b"s").unwrap();
        let mut hits = 0;
        // Poll until the pending connection is served.
        for _ in 0..50 {
            ctl.poll(|c| {
                if matches!(c, Cmd::Snapshot) {
                    hits += 1;
                }
                "OK snap step=7\n".to_string()
            });
            if hits > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(hits, 1);
        let mut buf = String::new();
        cli.read_to_string(&mut buf).unwrap();
        assert!(buf.contains("step=7"));

        let tp = root.join(format!("{unique}.trace"));
        let tp_s = tp.to_string_lossy().into_owned();
        let _ = std::fs::remove_file(&tp);
        let digest = "sha3-256:deadbeef";
        let mut tr = Trace::new(&tp_s, digest, 0, 64, 1).unwrap();
        tr.record(11);
        tr.record(22);
        tr.record(33);
        assert_eq!(tr.flush().unwrap(), 3);
        tr.record(44);
        assert_eq!(tr.flush().unwrap(), 4);
        let bytes = std::fs::read(&tp).unwrap();
        assert_eq!(bytes.len(), 32);
        assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 44);
        let meta = std::fs::read_to_string(format!("{tp_s}.meta")).unwrap();
        assert!(meta.contains(&format!("corpus_digest={digest}\n")));
        assert!(!meta.contains("corpus_sha256="));
        let _ = std::fs::remove_file(&tp);
        let _ = std::fs::remove_file(format!("{tp_s}.meta"));
    }
}
