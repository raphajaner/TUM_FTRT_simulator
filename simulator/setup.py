from setuptools import setup

setup(name='f110_gym',
      version='1.0',
      author='Raphael Trumpp',
      author_email='raphael.trumpp@gmail.com',
      url='https://f1tenth.org',
      install_requires=[
          'pyglet==1.5',
          'gymnasium==0.29.1',
          'opencv-python',
          'hydra-core',
          'numpy',
          'numba',
          'matplotlib',
          'scikit-learn',
      ]
      )
