from setuptools import find_packages, setup
from typing import List

HYPEN_E_DOT = "-e ."

def get_packages(file_path:str)->List[str]:
    """
        this function returns all the list of packages that need to be installed.
    """
    requirement_list = []
    with open(file_path) as file:
        requirement_list = file.readlines()
        requirement_list = [req.replace("\n","")for req in requirement_list]
        if HYPEN_E_DOT in requirement_list:
            requirement_list.remove(HYPEN_E_DOT)
    return requirement_list

setup(
    name="my_ml_project",
    version="0.0.1",
    author="Dinesh Dhami",
    author_email="dineshdhami0@gmail.com",
    packages=find_packages(),
    install_requires=get_packages('requirements.txt')
)