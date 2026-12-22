from setuptools import find_packages, setup

package_name = 'rover_gateway_bridge'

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
    description='Strict v1 /ws/robot WebSocket bridge for FastAPI Indoor_delivery_bot',
    license='MIT',
    entry_points={
        'console_scripts': [
            'ws_gateway_bridge_node = rover_gateway_bridge.ws_gateway_bridge_node:main',
        ],
    },
)
