# Testing

To run the tests, you need to have pytest and dials-data available in your environment and be on a machine with an NVIDIA GPU and the CUDA toolkit installed.
(These tests assume you have built in a folder called `build`.)
Run:
```bash
python -m pytest tests/ -v --regression
```
