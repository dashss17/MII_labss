from setuptools import setup, find_packages

setup(
    name='linear-regression-lipo',
    version='0.1.0',
    description='Лабораторная работа №3: Линейная регрессия',
    author='Семенова Дарья Владимировна',
    packages=find_packages(),
    install_requires=[
        'numpy>=1.20',
        'pandas>=1.3',
        'scipy>=1.7',
    ],
    extras_require={
        'test': ['pytest>=7.0'],
    },
    python_requires='>=3.8',
)