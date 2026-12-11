//! Ring bootstrap over a TCP sidecar (pure std). The p24 `MdExchange::Tcp`
//! pattern specialized to the ring: a coordinator collects each rank's
//! NIXL local metadata + registered buffer addresses, validates that all
//! ranks agree on the collective's shape, and broadcasts every entry. Ranks
//! then load only their successor's and predecessor's metadata.
//!
//! Wire format: all integers little-endian, md length-prefixed. Each rank
//! carries TWO mds (round 27): `md` is the link-SUCCESSOR agent's md (the
//! agent pinned toward the successor — the one whose registered buffers
//! the PREDECESSOR writes), `md_p` the link-PREDECESSOR agent's md (the
//! agent the rank uses to write its predecessor). Single-agent wires
//! (loopback, same-device pins) send the same bytes twice.
//! Client -> coord: [rank u32][world u32][elems u64][seg_elems u32]
//!                  [slots u32][md_len u32][md][md_p_len u32][md_p]
//!                  [data_addr u64][stage_addr u64][ack_addr u64]
//!                  [a2a_addrs: 4 × u64]  (round 29: the EP all-to-all
//!                  buffers — zero when the wire runs ring-only; a2a
//!                  peers require nonzero)
//! Coord -> client: [count u32] then count * ([rank u32][md_len u32][md]
//!                  [md_p_len u32][md_p][data_addr u64][stage_addr u64]
//!                  [ack_addr u64][a2a_addrs 4 × u64])
//!
//! The a2a fields are APPENDED (round 29) rather than a wire-format
//! version bump: every gate runs matching binaries, and `0` marks
//! ring-only entries so an a2a bind can fail loudly on a ring-only peer.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

#[derive(Clone, Debug)]
pub struct RankEntry {
    pub rank: u32,
    pub world: u32,
    pub elems: u64,
    pub seg_elems: u32,
    pub slots: u32,
    /// Link-successor agent's md (what my predecessor loads to write me).
    pub md: Vec<u8>,
    /// Link-predecessor agent's md (what my successor loads to write me;
    /// equal to `md` on single-agent wires).
    pub md_p: Vec<u8>,
    pub data_addr: u64,
    pub stage_addr: u64,
    pub ack_addr: u64,
    /// Round 29 EP all-to-all buffers (zero = ring-only bind).
    pub a2a_stage_fwd_addr: u64,
    pub a2a_stage_rev_addr: u64,
    pub ack_a2a_fwd_addr: u64,
    pub ack_a2a_rev_addr: u64,
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn get_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}
fn get_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

fn read_exact_or(stream: &mut TcpStream, n: usize) -> std::io::Result<Vec<u8>> {
    let mut v = vec![0u8; n];
    stream.read_exact(&mut v)?;
    Ok(v)
}

fn write_all_or(stream: &mut TcpStream, buf: &[u8]) -> std::io::Result<()> {
    stream.write_all(buf)
}

fn encode_client(e: &RankEntry) -> Vec<u8> {
    let mut b = Vec::new();
    put_u32(&mut b, e.rank);
    put_u32(&mut b, e.world);
    put_u64(&mut b, e.elems);
    put_u32(&mut b, e.seg_elems);
    put_u32(&mut b, e.slots);
    put_u32(&mut b, e.md.len() as u32);
    b.extend_from_slice(&e.md);
    put_u32(&mut b, e.md_p.len() as u32);
    b.extend_from_slice(&e.md_p);
    put_u64(&mut b, e.data_addr);
    put_u64(&mut b, e.stage_addr);
    put_u64(&mut b, e.ack_addr);
    put_u64(&mut b, e.a2a_stage_fwd_addr);
    put_u64(&mut b, e.a2a_stage_rev_addr);
    put_u64(&mut b, e.ack_a2a_fwd_addr);
    put_u64(&mut b, e.ack_a2a_rev_addr);
    b
}

fn decode_client(buf: &[u8]) -> RankEntry {
    let mut o = 0;
    let rank = get_u32(buf, &mut o);
    let world = get_u32(buf, &mut o);
    let elems = get_u64(buf, &mut o);
    let seg_elems = get_u32(buf, &mut o);
    let slots = get_u32(buf, &mut o);
    let md_len = get_u32(buf, &mut o) as usize;
    let md = buf[o..o + md_len].to_vec();
    o += md_len;
    let md_p_len = get_u32(buf, &mut o) as usize;
    let md_p = buf[o..o + md_p_len].to_vec();
    o += md_p_len;
    let data_addr = get_u64(buf, &mut o);
    let stage_addr = get_u64(buf, &mut o);
    let ack_addr = get_u64(buf, &mut o);
    RankEntry {
        rank,
        world,
        elems,
        seg_elems,
        slots,
        md,
        md_p,
        data_addr,
        stage_addr,
        ack_addr,
        a2a_stage_fwd_addr: get_u64(buf, &mut o),
        a2a_stage_rev_addr: get_u64(buf, &mut o),
        ack_a2a_fwd_addr: get_u64(buf, &mut o),
        ack_a2a_rev_addr: get_u64(buf, &mut o),
    }
}

/// Run the coordinator (blocking). Accepts `n` client connections, then
/// broadcasts all entries to every client. Fails loudly on any shape
/// disagreement between ranks.
pub fn coordinator(n: usize, port: u16) -> std::io::Result<()> {
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    coordinator_on(n, listener)
}

/// [`coordinator`] over a PRE-BOUND listener — the serving shape (TP
/// round 26): rank 0 binds the sidecar socket itself so it can order
/// "listener up" before its own wire bind, instead of sleeping.
pub fn coordinator_on(n: usize, listener: TcpListener) -> std::io::Result<()> {
    let mut entries: Vec<RankEntry> = Vec::with_capacity(n);
    let mut streams: Vec<TcpStream> = Vec::with_capacity(n);
    while entries.len() < n {
        let (mut stream, _) = listener.accept()?;
        let hdr = read_exact_or(&mut stream, 4)?;
        let len = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
        let body = read_exact_or(&mut stream, len)?;
        let e = decode_client(&body);
        if let Some(first) = entries.first() {
            if e.world != first.world
                || e.elems != first.elems
                || e.seg_elems != first.seg_elems
                || e.slots != first.slots
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "rank {} shape mismatch: ({},{},{},{}) vs ({},{},{},{})",
                        e.rank,
                        e.world,
                        e.elems,
                        e.seg_elems,
                        e.slots,
                        first.world,
                        first.elems,
                        first.seg_elems,
                        first.slots
                    ),
                ));
            }
        }
        if entries.iter().any(|x| x.rank == e.rank) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("duplicate rank {}", e.rank),
            ));
        }
        if e.rank >= e.world {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("rank {} out of world {}", e.rank, e.world),
            ));
        }
        eprintln!(
            "coord: rank {}/{} joined (md {} bytes)",
            e.rank + 1,
            e.world,
            e.md.len()
        );
        entries.push(e);
        streams.push(stream);
    }
    let mut broadcast = Vec::new();
    put_u32(&mut broadcast, entries.len() as u32);
    for e in &entries {
        put_u32(&mut broadcast, e.rank);
        put_u32(&mut broadcast, e.md.len() as u32);
        broadcast.extend_from_slice(&e.md);
        put_u32(&mut broadcast, e.md_p.len() as u32);
        broadcast.extend_from_slice(&e.md_p);
        put_u64(&mut broadcast, e.data_addr);
        put_u64(&mut broadcast, e.stage_addr);
        put_u64(&mut broadcast, e.ack_addr);
        put_u64(&mut broadcast, e.a2a_stage_fwd_addr);
        put_u64(&mut broadcast, e.a2a_stage_rev_addr);
        put_u64(&mut broadcast, e.ack_a2a_fwd_addr);
        put_u64(&mut broadcast, e.ack_a2a_rev_addr);
    }
    for mut s in streams {
        write_all_or(&mut s, &broadcast)?;
        s.flush()?;
    }
    eprintln!("coord: all {} ranks bootstrapped, exiting", n);
    Ok(())
}

/// Client side: send my entry, receive everyone's. `coord` is `host:port`.
pub fn client(coord: &str, mine: &RankEntry) -> std::io::Result<Vec<RankEntry>> {
    let mut stream = TcpStream::connect(coord)?;
    let body = encode_client(mine);
    write_all_or(&mut stream, &(body.len() as u32).to_le_bytes())?;
    write_all_or(&mut stream, &body)?;
    stream.flush()?;

    let hdr = read_exact_or(&mut stream, 4)?;
    let count = u32::from_le_bytes(hdr.try_into().unwrap()) as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        // Matches the coordinator's broadcast: [rank u32][md_len u32][md]
        // [md_p_len u32][md_p][data_addr u64][stage_addr u64][ack_addr u64]
        // — no per-entry length prefix.
        let head = read_exact_or(&mut stream, 8)?;
        let mut o = 0;
        let rank = get_u32(&head, &mut o);
        let md_len = get_u32(&head, &mut o) as usize;
        let md = read_exact_or(&mut stream, md_len)?;
        let head2 = read_exact_or(&mut stream, 4)?;
        let md_p_len = u32::from_le_bytes(head2.try_into().unwrap()) as usize;
        let md_p = read_exact_or(&mut stream, md_p_len)?;
        let addrs = read_exact_or(&mut stream, 24 + 32)?;
        let mut o = 0;
        let data_addr = get_u64(&addrs, &mut o);
        let stage_addr = get_u64(&addrs, &mut o);
        let ack_addr = get_u64(&addrs, &mut o);
        let a2a_stage_fwd_addr = get_u64(&addrs, &mut o);
        let a2a_stage_rev_addr = get_u64(&addrs, &mut o);
        let ack_a2a_fwd_addr = get_u64(&addrs, &mut o);
        let ack_a2a_rev_addr = get_u64(&addrs, &mut o);
        entries.push(RankEntry {
            rank,
            world: mine.world,
            elems: mine.elems,
            seg_elems: mine.seg_elems,
            slots: mine.slots,
            md,
            md_p,
            data_addr,
            stage_addr,
            ack_addr,
            a2a_stage_fwd_addr,
            a2a_stage_rev_addr,
            ack_a2a_fwd_addr,
            ack_a2a_rev_addr,
        });
    }
    Ok(entries)
}
