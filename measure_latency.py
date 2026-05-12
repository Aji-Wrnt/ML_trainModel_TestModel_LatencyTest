import joblib
import numpy as np
import time

model = joblib.load("saved_model.pkl")

sample_data = np.array([[63,1,3,145,233,1,0,150,0,2.3,0,0,1]])

start = time.time()

prediction = model.predict(sample_data)

end = time.time()

latency = end - start

print("Prediction:", prediction)
print("Latency:", latency, "seconds")   