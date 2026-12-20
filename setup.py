from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension
setup(ext_modules=[Pybind11Extension("deriv_workstation._native", ["cpp/src/bindings.cpp","cpp/src/pricing.cpp","cpp/src/monte_carlo.cpp","cpp/src/path_mc.cpp"], include_dirs=["cpp/include"], cxx_std=20)])
