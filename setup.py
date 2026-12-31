from setuptools import find_packages, setup
from os import path

VERSION = '1.2.1'
DESCRIPTION = 'Matplotlib figure viewer GUI'
this_directory = path.abspath(path.dirname(__file__))
with open(path.join(this_directory, 'README.md'), encoding='utf-8') as f:
    LONG_DESCRIPTION = f.read()
REPO = "https://github.com/dacts23/plotcollector"
setup(
        name="plotcollector",
        version=VERSION,
        license="MIT",
        author="David Ávila",
        author_email="dacts_23@hotmail.com",
        url=REPO,
        description=DESCRIPTION,
        long_description=LONG_DESCRIPTION,
        long_description_content_type='text/markdown',
        packages=find_packages(),
        include_package_data=True,
        python_requires=">=3.9",
        install_requires=["PySide6", "matplotlib>=3.8"],
        keywords=['python', 'plotcollector', "matplotlib", "GUI"],
        classifiers=[
            "Development Status :: 4 - Beta",
            "Intended Audience :: Education",
            "Programming Language :: Python :: 3"
        ]
)
