from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension
setup(ext_modules=[Pybind11Extension("finos_core._native", ["cpp/src/bindings.cpp","cpp/src/pricing.cpp","cpp/src/monte_carlo.cpp"], include_dirs=["cpp/include"], cxx_std=20)])
