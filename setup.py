from setuptools import setup, find_packages

setup(name='qstate_ml',
      version='1.0',
      description=("Machine-learning functions for use at QState"),
      long_description=open('README.txt').read(),
      classifiers=[
        'Development Status :: 4 - Beta',
        'Programming Language :: Python :: 3.7',
      ],
      author='QState software group',
      author_email='jean-pierre.schott@qstatebio.com',
      #license='MIT',
      packages=find_packages(),
      install_requires=[
          'pandas >= 0.25.0',
		  'numpy >= 1.17.0',
		  'matplotlib >= 3.0.0',
		  'seaborn >= 0.8.0',
		  'scikit-learn >= 0.21.0',
		  'openpyxl',
		  'mysqlclient',
		  'cx_Oracle',
		  'boto3', 
		  'xlrd'
      ],
      # include_package_data=True,
      zip_safe=False)