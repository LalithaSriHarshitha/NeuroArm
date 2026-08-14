from setuptools import setup, find_packages

setup(
    name="neuroarm-cloud",
    version="1.0.0",
    description="High-Throughput Arm64 Cloud Inference & Autonomous MCP Agent Engine",
    author="NeuroArm Team",
    author_email="dev@neuroarm.org",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "requests>=2.28.0",
        "typing_extensions>=4.5.0",
    ],
    extras_require={
        "server": ["fastapi>=0.100.0", "uvicorn>=0.22.0", "psutil>=5.9.0"],
        "dev": ["pytest>=7.3.0"],
    },
    entry_points={
        "console_scripts": [
            "neuroarm=neuroarm.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
