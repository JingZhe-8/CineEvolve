# Storyboard inference

The release covers story planning, generation, critique and revision through the final storyboard. The default renderer exports one 1280 × 720 PNG per shot. Video synthesis is a separate stage of the paper.

- [Run a story](../README.md#inference) or [keep both services running](inference.md#persistent-services).
- [View the examples](../examples/README.md) and [verify a run](reproducibility.md).
- [Follow the controller](architecture.md) from the command line to the two model services.
- [Prepare and verify the model files](../models/README.md).

The controller can carry unchanged shots forward during a revision. Each example contains a single run’s complete final selection. The examples illustrate the workflow and do not measure average performance.

`tools/release_check.py` checks the paper teaser separately from the files listed in [the example image manifest](../examples/demo_assets.json). Local weights, run folders, credentials and build caches do not belong in a source release. See [LICENSE](../LICENSE) and [NOTICE](../NOTICE).
