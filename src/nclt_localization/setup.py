import os
from glob import glob
from setuptools import setup

package_name = 'nclt_localization'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='ROS2 EKF localization pipeline for the NCLT dataset',
    license='MIT',
    entry_points={
        'console_scripts': [
            'evaluation_node = nclt_localization.evaluation_node:main',
            'custom_ekf_node = nclt_localization.custom_ekf_node:main',
        ],
    },
)
