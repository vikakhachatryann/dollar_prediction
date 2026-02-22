import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression


x_days = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
           11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
           21, 22, 23, 24, 25, 26, 27, 28, 29]).reshape(-1,1)

y_course = [404.79, 404.79, 405.28, 405.42, 405.22, 405.22, 405.22, 405.23, 405.61, 405.48, 405.01, 405.35, 405.35, 405.35, 405.49, 405.61, 405.49, 405.25, 405.42, 	405.42, 405.42, 405.15, 405.12, 404.76, 404.21, 403.61, 403.61, 403.61, 403.81]

model = LinearRegression()
model.fit(x_days, y_course)

new_days_course = model.predict([[30]])
new_day = 30

x_days = np.vstack([x_days, new_day]) #vstack vor stolbikov tiv avelana
y_course.append(new_days_course[0])

plt.plot(x_days, y_course, marker='.')
plt.title('January')
plt.grid(True)
plt.show()
print (new_days_course)


import matplotlib.pyplot as plt
from scipy import stats
import numpy as np


x_days =[1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
           11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
           21, 22, 23, 24, 25, 26, 27, 28, 29]
y_course = [404.79, 404.79, 405.28, 405.42, 405.22, 405.22, 405.22, 405.23, 405.61, 405.48, 405.01, 405.35, 405.35, 405.35, 405.49, 405.61, 405.49, 405.25, 405.42, 	405.42, 405.42, 405.15, 405.12, 404.76, 404.21, 403.61, 403.61, 403.61, 403.81]

slope, intercept, r, p, std_err = stats.linregress(x_days, y_course)

def f(x):
  return slope * x + intercept

mymodel = list(map(f, x_days))

plt.scatter(x_days, y_course)
plt.plot(x_days, mymodel)
plt.show()
