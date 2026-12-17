from setuptools import setup, find_packages

setup(
    name="rmpc",
    version="0.1.0",
    description="Residual-corrected MPC for GRITSBots (AE 8803 final project)",
    packages=find_packages(include=["rmpc", "rmpc.*", "p3_lib", "p3_lib.*"]),
)
