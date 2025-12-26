from setuptools import setup
from setuptools import find_packages

exclude_dirs = ("configs",)

# for install, do: pip install -ve .

setup(
    name='plato',
    version="0.0.1",
    description="PLATO-TTA: Prototype-Guided Pseudo-Labeling and Adaptive Tuning for Multi-Modal Test-Time Adaptation of 3D Segmentationn",
    install_requires=[
        'yacs', 
        'nuscenes-devkit==1.1.11', 
        'tabulate', 
        'opencv-python==4.5.5.64', 
        'Werkzeug==2.2.2',
        'timm==0.4.12',
        'openpyxl',
        'imageio'],
    packages=find_packages(exclude=exclude_dirs),
)