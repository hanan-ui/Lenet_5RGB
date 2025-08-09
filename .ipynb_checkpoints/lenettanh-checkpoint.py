import numpy as np
from PIL import Image
import os
import cv2 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import confusion_matrix

# Fonctions d'activation
def Tanh(z):
    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))

def Tanh_derivative(z):
    d = Tanh(z)
    return 1 - d**2

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)

# Data loading
def load_images_and_labels(data_dir, image_size=(32, 32)):
    images, labels = [], []
    for label in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label)
        if os.path.isdir(label_path):
            for img_name in os.listdir(label_path):
                img_path = os.path.join(label_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, image_size)
                    images.append(img)
                    labels.append(label)
    return np.array(images), labels

# Classe du modèle
class Build_lenet:
    def __init__(self, input_shape, num_classes, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0  # time step

        input_dim = np.prod(input_shape)
        self.W1 = np.random.randn(128, input_dim) * 0.01
        self.b1 = np.zeros(128)
        self.W2 = np.random.randn(num_classes, 128) * 0.01
        self.b2 = np.zeros(num_classes)

        # Adam params (m = moyenne, v = variance)
        self.mW1, self.vW1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        self.mb1, self.vb1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        self.mW2, self.vW2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        self.mb2, self.vb2 = np.zeros_like(self.b2), np.zeros_like(self.b2)

    def forward(self, x):
        x_flat = x.reshape(x.shape[0], -1).T
        self.x = x_flat
        self.z1 = self.W1 @ self.x + self.b1[:, None]
        self.a1 = np.tanh(self.z1)
        self.z2 = self.W2 @ self.a1 + self.b2[:, None]
        self.a2 = softmax(self.z2)
        return self.a2

    def compute_loss(self, y_true, y_pred):
        return -np.mean(np.sum(y_true.T * np.log(y_pred + 1e-8), axis=0))

    def compute_accuracy(self, y_true, y_pred):
        return np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=0))

    def adam_update(self, param, grad, m, v):
        self.t += 1
        m = self.beta1 * m + (1 - self.beta1) * grad
        v = self.beta2 * v + (1 - self.beta2) * (grad ** 2)

        m_corr = m / (1 - self.beta1 ** self.t)
        v_corr = v / (1 - self.beta2 ** self.t)

        param -= self.lr * m_corr / (np.sqrt(v_corr) + self.epsilon)
        return param, m, v

    def backward(self, y_true):
        m = y_true.shape[0]
        dz2 = self.a2 - y_true.T
        dW2 = dz2 @ self.a1.T / m
        db2 = np.mean(dz2, axis=1)

        da1 = self.W2.T @ dz2
        dz1 = da1 * (1 - np.tanh(self.z1)**2)
        dW1 = dz1 @ self.x.T / m
        db1 = np.mean(dz1, axis=1)

        # Mise à jour Adam
        self.W2, self.mW2, self.vW2 = self.adam_update(self.W2, dW2, self.mW2, self.vW2)
        self.b2, self.mb2, self.vb2 = self.adam_update(self.b2, db2, self.mb2, self.vb2)
        self.W1, self.mW1, self.vW1 = self.adam_update(self.W1, dW1, self.mW1, self.vW1)
        self.b1, self.mb1, self.vb1 = self.adam_update(self.b1, db1, self.mb1, self.vb1)

    def predict(self, x):
        return np.argmax(self.forward(x), axis=0)

"""
# Chargement des labels
labels_df = pd.read_csv('amhcd-data-64/labels-map.csv', header=None)
labels_df.columns = ['path', 'label']
labels_df.dropna(inplace=True)

print(f"Exemples de chemins :\n{labels_df['path'].head()}")

# Correction automatique du chemin si nécessaire
def corriger_chemin(rel_path):
    if rel_path.startswith('./'):
        rel_path = rel_path[2:]  
    if 'images-data-64' in rel_path:
        rel_path = rel_path.replace('images-data-64', 'amhcd-data-64')
    else:
        rel_path = os.path.join('amhcd-data-64', rel_path)
    return rel_path

# Chargement des images
images = []
labels = []

for idx, row in labels_df.iterrows():
    img_path = corriger_chemin(row['path'])
    if os.path.exists(img_path):
        img = Image.open(img_path).convert('L')
        img = img.resize((32, 32))
        img_array = np.array(img)
        images.append(img_array)
        labels.append(row['label'])
    else:
        print(f"Image non trouvée : {img_path}")
"""
# Load and preprocess data
data_dir = r"C:\Users\LENOVO\Desktop\lenertRGB\AMHCD_64"  
images, labels = load_images_and_labels(data_dir)
images = images.astype(np.float32) / 255.0


# Prétraitement
images = np.array(images).astype('float32') / 255.0
images = images.reshape(images.shape[0], 32, 32, 1)

label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

onehot_encoder = OneHotEncoder(sparse_output=False)
labels_onehot = onehot_encoder.fit_transform(labels_encoded.reshape(-1, 1))

# Division en ensembles
x_train, x_test, y_train, y_test = train_test_split(images, labels_onehot, test_size=0.2, random_state=42)

print(f'Train: {x_train.shape}, {y_train.shape} | Test: {x_test.shape}, {y_test.shape}')

# Affichage de quelques exemples
plt.figure(figsize=(12, 3))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[i].reshape(32, 32), cmap='gray')
    plt.title(f"Vrai: {label_encoder.inverse_transform([np.argmax(y_test[i])])[0]}")
    plt.axis('off')
plt.suptitle("Exemples d'images test (labels réels)")
plt.show()

x_train_final, x_val, y_train_final, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42)

# Initialisation du modèle
num_classes = len(np.unique(labels_encoded))
model = Build_lenet((32, 32, 1), num_classes)

epochs = 200
losses_train, accs_train = [], []
losses_val, accs_val = [], []

for epoch in range(epochs):
    # Forward & Backward sur le train
    y_pred_train = model.forward(x_train_final)
    loss_train = model.compute_loss(y_train_final, y_pred_train)
    acc_train = model.compute_accuracy(y_train_final, y_pred_train)
    model.backward(y_train_final)

    # Évaluation sur validation (sans backward)
    y_pred_val = model.forward(x_val)
    loss_val = model.compute_loss(y_val, y_pred_val)
    acc_val = model.compute_accuracy(y_val, y_pred_val)

    losses_train.append(loss_train)
    accs_train.append(acc_train)
    losses_val.append(loss_val)
    accs_val.append(acc_val)

    print(f"Epoch {epoch+1:03d}: "
          f"Train Loss={loss_train:.4f}, Acc={acc_train:.4f} | "
          f"Val Loss={loss_val:.4f}, Acc={acc_val:.4f}")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(losses_train, label='Train')
plt.plot(losses_val, label='Validation')
plt.title("Perte")
plt.legend()

plt.subplot(1,2,2)
plt.plot(accs_train, label='Train')
plt.plot(accs_val, label='Validation')
plt.title("Précision")
plt.legend()
plt.show()


# Entraînement
losses, accuracies = [], []
losses, accuracies = [], []
for epoch in range(200):
    y_pred = model.forward(x_train)
    loss = model.compute_loss(y_train, y_pred)
    acc = model.compute_accuracy(y_train, y_pred)
    model.backward(y_train)
    losses.append(loss)
    accuracies.append(acc)
    print(f"Epoch {epoch+1}: Loss={loss:.4f}, Accuracy={acc:.4f}")


# Évaluation
y_pred_test = model.forward(x_test)
test_acc = model.compute_accuracy(y_test, y_pred_test)
print(f"Test accuracy: {test_acc:.4f}")

# Courbes
plt.figure(figsize=(12,5))
plt.subplot(1, 2, 1)
plt.plot(losses, label="Loss")
plt.title("Courbe de la perte")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(accuracies, label="Accuracy")
plt.title("Courbe de l'accuracy")
plt.legend()
plt.show()

# Matrice de confusion
y_true = np.argmax(y_test, axis=1)
y_pred_labels = np.argmax(y_pred_test, axis=0)
cm = confusion_matrix(y_true, y_pred_labels)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Matrice de confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.show()

# Affichage des prédictions
predictions = model.predict(x_test[:5])
plt.figure(figsize=(12, 3))
for i in range(5):
    plt.subplot(1, 5, i+1)
    plt.imshow(x_test[i].reshape(32, 32), cmap='gray')
    pred = label_encoder.inverse_transform([predictions[i]])[0]
    true = label_encoder.inverse_transform([np.argmax(y_test[i])])[0]
    plt.title(f"Prédit: {pred}", color='green' if pred == true else 'red')
    plt.axis('off')
plt.suptitle("Prédictions du modèle (vert = correct, rouge = erreur)")
plt.show()
