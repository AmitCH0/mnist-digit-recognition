from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

(x_train,y_train),(x_test,y_test) = mnist.load_data()

fig, axes = plt.subplots(2,5, figsize=(10,5))
for i in range(10):
    ax = axes[i//5, i%5]
    idx = (y_train == i).nonzero()[0][0]
    ax.imshow(x_train[idx], cmap='gray')
    ax.set_title(f"Digit: {i}")
    ax.axis('off')
plt.tight_layout()
plt.show()