# Architecture

`run.sh` validates the story and checks the two services. Its optional `--local` mode starts dedicated services for a single run. The command-line entry runs the storyboard controller using a policy server and a FLUX image server.

```text
inference CLI -> runtime controller -> policy (local VLM HTTP)
                        |              initial / evaluation / revision
                        +-> executor -> tools (FLUX HTTP)
                        +-> store (versions, rejected attempts, evidence)
                        +-> protocol + scoring + frozen prompts

```

`protocol` owns tool-call parsing, shot IDs and message schemas. `prompts` packages all final manifest resources and verifies their hashes. `runtime` owns execution dependency order, scoring and version selection. `policy` and `tools` are network adapters and can be replaced through the existing interfaces.

The exact tested bounded protocol retry controller is retained: at most three protocol attempts with deterministic seed offsets, and one infrastructure retry in the underlying request path. These retries do not increase the outer storyboard budget. Rejected revisions and no-ops below threshold consume an outer attempt. Full trajectories are never retried automatically by the CLI.

The CLI keeps failed staging files instead of deleting them, writes a per-run manifest, and copies the delivered images byte-for-byte after checking SHA256. This packaging does not rescore, edit, cherry-pick or combine images across trajectories.

The FLUX server and inference client must see the same absolute paths. One host or a deliberately shared filesystem is supported. The default server binds to loopback and is intended for trusted local use.
