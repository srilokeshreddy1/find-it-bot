from setuptools import setup

package_name = "findit_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="srilokeshreddy1",
    description="ROS 2 adapter nodes for Find-It Bot.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "frontier_explorer = findit_ros.frontier_explorer:main",
            # perception_node and save_frames need torch/Pillow: run them with
            # `python -m findit_ros.<name>` inside .venv-perception instead of ros2 run
        ],
    },
)
