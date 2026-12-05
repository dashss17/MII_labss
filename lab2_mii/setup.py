from setuptools import setup, find_packages

setup(
    name='random-matrices',
    version='0.1.0',
    description='Лабораторная работа №2: свойства случайных матриц',
    author='Семенова Дарья Владимировна',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.20',
        'matplotlib>=3.5',
    ],
    extras_require={
        'test': ['pytest>=7.0'],
    },
    python_requires='>=3.8',
)