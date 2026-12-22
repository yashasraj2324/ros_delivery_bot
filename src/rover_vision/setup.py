from setuptools import find_packages, setup

package_name = 'rover_vision'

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
    description='ArUco solvePnP detector and printable marker sheet generator',
    license='MIT',
    entry_points={
        'console_scripts': [
            'aruco_detector_node = rover_vision.aruco_detector_node:main',
        ],
    },
)
