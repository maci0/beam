# Wire protocol

One framing for every link: the shim↔daemon unix socket, the head↔worker-daemon
TCP connection, and the daemon↔actor-worker unix socket.

## Frame

```
┌────────────────┬──────────────────────┬─────────────────────────┐
│ 4 bytes        │ N bytes              │ plen bytes              │
│ uint32 BE = N  │ JSON header          │ raw payload (optional)  │
└────────────────┴──────────────────────┴─────────────────────────┘
```

- The 4-byte big-endian length covers only the JSON header.
- The header's `plen` field gives the length of the raw payload that follows.
  The payload is opaque bytes: cloudpickled Python objects (class+args, method
  args, return values). The daemon never unpickles it; only the shim and the
  actor worker do. It does relay it verbatim: `put` payloads are held in the
  daemon's `objects` dict, which is capped and reclaims the oldest completed,
  unpinned slots past `_OBJECT_CAP` (in-flight and in-read slots are never
  dropped, so the store can exceed the cap while work is outstanding), and every
  handler forwards the raw payload to the next hop. Anyone who can open a daemon
  socket therefore supplies bytes that are eventually unpickled elsewhere — see
  docs/THREAT_MODEL.md.

## Header fields

| field    | type   | meaning                                              |
|----------|--------|------------------------------------------------------|
| `t`      | string | message type (e.g. `create_actor`, `call`, `get`)    |
| `reqid`  | int    | request id, echoed on the response                   |
| `resp`   | bool   | true on a response frame                             |
| `err`    | string | error text; the caller raises if set                 |
| `plen`   | int    | payload byte length following the header             |
| …        |        | type-specific fields below                           |

A request carries `t` + `reqid` + type-specific fields. Its response echoes
`reqid` with `resp=true`, sets `t` to `<request>_ok` (e.g. `create_actor` →
`create_actor_ok`, `get` → `get_ok`), and carries either the reply fields below
or `err`. Even messages whose reply column is `n/a` still get an acknowledgement
frame (`hello_ok`, `init_ok`, `kill_ok`, …) that the caller awaits; `n/a` means it
carries no fields beyond the standard `t`/`reqid`/`resp`. A single connection is
a bidirectional mux: both ends may issue requests; responses are matched by
`reqid`.

## Message types

Payload column: ✓ means the frame carries a cloudpickled payload.

| `t`             | direction              | request fields        | reply fields           | payload |
|-----------------|------------------------|-----------------------|------------------------|---------|
| `hello`         | worker daemon → head   | `node` `ip` `ngpu`    | n/a                      |         |
| `worker_hello`  | actor worker → daemon  | `actor`               | n/a                      |         |
| `actor_gone`    | worker daemon → head   | `actor`               | n/a                      |         |
| `status`        | client/worker → head   | n/a                     | `nodes[]`              |         |
| `create_pg`     | client → head          | `specs[]`             | `pg`                   |         |
| `remove_pg`     | client → head          | `pg`                  | n/a                      |         |
| `pg_table`      | client → head          | `pg` (optional)       | `data`                 |         |
| `resources`     | client → head          | n/a                     | `data`                 |         |
| `create_actor`  | client → head → owner  | `ngpu` `pg` `bundle` `name` `ns` (opt) | `actor` `gpus` `node` / `actor` `existing` | ✓ (in)  |
| `get_actor`     | client → head          | `name` `ns`           | `actor` (null if none) |         |
| `init`          | daemon → actor worker  | n/a                     | n/a                      | ✓ (in)  |
| `call`          | client → head → owner  | `actor` `method`      | `obj`                  | ✓ (in)  |
| `method`        | daemon → actor worker  | `method`              | n/a                      | ✓ both  |
| `kill`          | client → head → owner  | `actor`               | n/a                      |         |
| `put`           | client → local daemon  | n/a                     | `obj`                  | ✓ (in)  |
| `get`           | client → head → owner  | `obj` `timeout` (opt) | n/a                      | ✓ (out) |
| `stat`          | client → head → owner  | `obj` `timeout` (opt) | `ready` (bool)         |         |

Notes:

- **`specs`** is the placement-group bundle list, e.g. `[{"GPU":1},{"GPU":1}]`.
- **`nodes[]`** entries: `node`, `ip`, `ngpu`, `used`, `alive`, `head`.
- **`data`** (pg_table) is `{ "bundles": [ {"node","spec"}, … ] }` for one group,
  or `{ "pgs": { id: [...] } }` for all. The shim turns this into ray's
  `{"bundles_to_node_id": {idx:node}, "bundles": {idx:spec}}` with integer keys.
- **`data`** (resources) is `{ node_id: {"GPU": free, "CPU": 1.0} }`.
- **`gpus`** is the physical GPU id list assigned to the actor; the worker also
  receives it as `BEAM_GPU_IDS` and reports it from `ray.get_gpu_ids()`.
- **`stat`** never sets `err` for a not-ready object; it returns `ready: false`.
  This is deliberate: `ray.wait` polls `stat` and must not raise on not-ready.
- **`node`** on `create_actor_ok` is the owning node on every path. Up to v0.2.0
  it was set only when the head pushed the create to a remote daemon, so a
  locally hosted actor answered without an owner and the caller had nothing to
  report from `get_runtime_context()`.
- **`timeout`** (optional, seconds, on `get` and `stat`) is the caller's
  *remaining* budget, not a fixed timeout: the shim computes one deadline per
  call and sends the time left on each round-trip, so it shrinks as the wait
  proceeds. Absent means "no deadline" - `get` waits for the value, `stat`
  reports readiness. A daemon forwards the field on the hop (`_forward_head`
  passes the message through) and bounds that hop by the same budget,
  answering `stat` not-ready when it expires.
- **`name`** / **`ns`** on `create_actor` register a named actor on the head,
  keyed by (namespace, name). If a live actor already holds the key, the head
  places nothing and replies `actor` (the holder) with `existing: true`; the
  shim returns it for `get_if_exists` and raises `ValueError` otherwise. A
  forwarding worker daemon neither owns nor cleans up an `existing` reply. A
  name is free once its actor leaves the head's routing table (kill,
  `actor_gone`, node loss). A non-string or empty `name`, or a non-string
  `ns`, is an `err` on both messages.
- **`actor_gone`** is a worker daemon reporting that an actor's process died or
  was reaped locally. The head drops routing for that actor and frees its
  placement-group bundle, but keeps the PG itself until `remove_pg` or a driver
  disconnect releases it.

## Routing

```mermaid
flowchart TD
    REQ["request reaches a daemon<br/>(create_actor / call / kill)"] --> ISHEAD{head?}
    ISHEAD -->|yes| PLACE["decide owner node,<br/>route to it (or host locally)"]
    ISHEAD -->|no| HASID{"pre-assigned id?<br/>(actor field present)"}
    HASID -->|"yes: pushed by head"| LOCAL["host / dispatch locally"]
    HASID -->|"no: from a local driver"| FWD["forward to head"]
    FWD --> PLACE
```

This is what lets the driver run on any node: a request from a local driver on a
worker has no head-assigned id, so the worker forwards it to the head for
placement; a request the head pushed down already carries the id and is handled
locally.

The head is the hub. For a request about a remote actor or object:

- `create_actor`: head picks the bundle's node, pushes `create_actor` to that
  worker daemon (or hosts locally).
- `call`: head forwards to the owner daemon, which allocates the `obj` id (with
  its own node prefix), dispatches the method asynchronously, and returns the id
  immediately.
- `get` / `stat`: the `obj` id encodes the owner node; the head forwards to that
  daemon. A worker daemon that somehow needs a non-local object forwards to the
  head.

Object ids look like `n1a2b3c4-o57`; the owner is everything before `-o`.

## Mixed-version clusters

Every node in a cluster runs the same beam release, and the release workflow
publishes the wheel, the sdist, and the bind-mount bundle under one tag, so a
deployment is one version by construction. If nodes are nevertheless mixed, the
framing stays compatible in both directions:

- A **new client against an old daemon** works. The optional `timeout` field on
  `get`/`stat` is an extra header key, and an older daemon ignores keys it does
  not read. It answers `stat` unbudgeted, so the client's own deadline is what
  bounds the wait; `get` ends when the daemon's own budget expires.
- An **old client against a new daemon** works too: `timeout` is optional, and
  absent means "no deadline", which is what an old client meant.
- Both new is the only combination that gets the hop-bounded `stat`, so a
  dropped worker node ends a `wait` at the caller's timeout instead of after the
  daemon's internal RPC deadline.

What improves with version is *honoring* a deadline, not *reading* one.
`create_actor_ok` gained `node` on the local-host path, which is additive: a
caller that reads it when present and ignores it when absent is correct against
both.
