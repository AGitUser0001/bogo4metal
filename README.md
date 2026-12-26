# bogo4metal

A Metal 4 GPU worker for the [bogosort crowd-compute project](https://bogo.swapjs.dev).

It averaged 10.3 billion shuffles per second on an M3 Pro over a 10-hour live run that
was mostly idle otherwise, and runs at about 8 to 9 billion while the Mac is in use. All
35,968 reports from that run were accepted. Every reported shuffle is recomputed on the
CPU before it is sent.

Requires macOS 26 or later, a Mac that supports Metal 4, and Swift 6.2 or later.

## Use

```sh
swift build -c release
.build/release/bogo4metal bench --seconds 10   # offline speed test
.build/release/bogo4metal run                  # connect and contribute
```

`run` needs `BOGO_UUID`, `BOGO_NICK` and `BOGO_CODE`, from the environment or from a
`.env` file in the current folder. Stop it with Ctrl-C. Useful options:

- `--duty 0.5` uses the GPU about half of the time.
- `--seconds N` stops after N seconds.
- `--max-rejected N` stops once more than N reports are rejected in one lease (default 10).

Run one worker per machine.

## Test

```sh
swift test
```

The tests compare the kernel with a CPU implementation and with known results from
fastbogo. To test the client without the real server, start `python3
Tests/mock_server.py` and follow the instructions at the top of that file.

## Reporting the best score

`best_correct` must be the best shuffle **since the previous report**. It is not the
best of the lease. Some API documentation has a sample client that never resets it.
The server has accepted such reports, so the mistake does not show up as a rejection;
the same lucky shuffle is just counted again every second.

Here each GPU scan belongs to one report window, and the worker refuses to send a best
from outside the window being reported. The mock server checks this as well.

## How it works

- `Kernel.swift`: the Metal kernel. It draws only the first cards, discards shuffles
  that can no longer beat the current best, and recomputes the few survivors exactly.
- `MetalScanner.swift`: runs scans through the Metal 4 API.
- `LeaseTracker.swift`: splits a lease into scans and report windows.
- `Worker.swift`: the server connection.
- `prototype/`: the original benchmark this project started from.

The bound on the final score, the reuse of SplitMix64 outputs, the lookup tables and
the choice of depth by floor follow ideas documented by
[bogo-turbo](https://github.com/Mafiosoweb1/bogo-turbo) (MIT).
[fastbogo](https://github.com/Glitch752/fastbogo) served as a reference for the
protocol and for expected results. No code from either project is included.

## License

BSD 3-Clause. See [LICENSE.md](LICENSE.md).
