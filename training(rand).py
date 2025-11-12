import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np


data_dict = pickle.load(open('./data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

model = RandomForestClassifier()

model.fit(x_train, y_train)

y_predict = model.predict(x_test)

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


f = open('Randf_model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
