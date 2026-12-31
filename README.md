


## Overview

This repository hosts the compiled NNUE network releases for **SparkFish**.
> **Note:** Starting with **SparkFish 4.0**, the default NNUE network is embedded directly inside the engine executable. You only need to download files from this repository if you are running **SparkFish 3.x**, building from source, or testing/swapping specific network checkpoints.

## To use network:

1. Download the matching network file for your SparkFish version from [Releases](https://github.com/Charles017001/Sparkfish-Net/releases).
2. Place the network file in your SparkFish directory (or specify its full path via the UCI `EvalFile` option if loading externally):
   ```text
   setoption name EvalFile value /path/to/LiteFishnet-121426.bin
