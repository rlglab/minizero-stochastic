# MiniZero Stochastic

MiniZero Stochastic is a development branch of [MiniZero](https://github.com/rlglab/minizero) for *Stochastic AlphaZero* and *Stochastic MuZero*, which will soon be integrated into the main MiniZero repository.

If you use MiniZero Stochastic for research, please consider citing our paper as follows:
```
@article{wu2024minizero,
  title={MiniZero: Comparative Analysis of AlphaZero and MuZero on Go, Othello, and Atari Games},
  author={Wu, Ti-Rong and Guei, Hung and Peng, Pei-Chiun and Huang, Po-Wei and Wei, Ting Han and Shih, Chung-Chin and Tsai, Yun-Jui},
  journal={IEEE Transactions on Games},
  year={2024},
  publisher={IEEE}
}
```

## Usage

This project only supports environments derived from [`StochasticEnv`](minizero/minizero/environment/stochastic/stochastic_env.h), such as [2048](minizero/minizero/environment/stochastic/puzzle2048/puzzle2048.h) and [Tetris Block Puzzle](minizero/minizero/environment/stochastic/tetrisblockpuzzle/tetrisblockpuzzle.h).

Please refer to the [MiniZero README](minizero/README.md) for detailed usage.

## References

- [Planning in Stochastic Environments with a Learned Model (Stochastic AlphaZero and Stochastic MuZero)](https://openreview.net/forum?id=X6D9bAHhBQ1)
- [MiniZero](https://github.com/rlglab/minizero)
