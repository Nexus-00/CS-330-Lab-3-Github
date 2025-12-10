# CS-330-Lab-3-Github

- This repository contains the American Sign Language Classification Dataset. The classifier takes an image of a hand gesture representing an American Sign Language letter and predicts the corresponding letter. Unlike the original MINST dataset, this one is more complex, using higher resolution images that are more practical for real-world applications.

- The inputs include csv files containing 28x28 grayscale pixel values for each image.

- The outputs are the predicted letters from A-Z based on the input images, excluding J and Z which involve motion.

- This dataset was found on Kaggle: https://www.kaggle.com/datasets/datamunge/sign-language-mnist/data

- To use this project, run the training code, and it will output a model file. Then, you can run the test code using the model file and a test image to get the predicted letter. You can do this by downloading the dataset from Kaggle, and save the CSV file to "./data/sign_mnist_train/sign_mnist_train.csv" for training and "./data/sign_mnist_test/sign_mnist_test.csv" for testing.

- Run these commands to perform data analysis:
```bash
pip install -r requirements.txt
python Lab3.py --file "DATA/sign_mnist_train/sign_mnist_train.csv"
```

- Group Member Contributions:
  - Randy Nguyen


