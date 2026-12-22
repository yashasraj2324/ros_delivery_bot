from setuptools import find_packages, setup

package_name = 'rover_navigation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Yashas Raj',
    maintainer_email='yashasraj2324@users.noreply.github.com',
    description='Mode 2 A* planner with 2-tier avoidance and ArUco docking',
    license='MIT',
    entry_points={
        'console_scripts': [
            'planner_nav_node = rover_navigation.planner_nav_node:main',
        ],
    },
)
