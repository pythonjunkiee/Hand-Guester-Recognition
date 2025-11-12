import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np

data_dict = pickle.load(open('./data.pickle', 'rb'))
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# Create and train the KNN classifier
knn = KNeighborsClassifier()
knn.fit(x_train, y_train)

# Make predictions on the test set
y_predict = knn.predict(x_test)

# Calculate evaluation metrics
score = accuracy_score(y_test, y_predict)
precision = precision_score(y_test, y_predict, average='weighted')
recall = recall_score(y_test, y_predict, average='weighted')
f1 = f1_score(y_test, y_predict, average='weighted')
cm = confusion_matrix(y_test, y_predict)

# Print the evaluation results
print('{}% of samples were classified correctly!'.format(score * 100))
print('This model is {}% precise!'.format(precision * 100))
print("Recall:", recall)
print("F1 Score:", f1)
print("Confusion Matrix:\n", cm)

# Save the trained model
f = open('knn_model.p', 'wb')
pickle.dump({'model': knn}, f)
f.close()