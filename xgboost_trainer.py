import pandas as pd
import glob
import numpy as np
import xgboost as xgb
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, confusion_matrix, accuracy_score, f1_score, balanced_accuracy_score
from xgboost import XGBClassifier

import label_mapper

label_map = label_mapper.get_8_class_int_labels()

#read in data
csv_files = glob.glob('CIC_IOT_Dataset2023/Merged*.csv')
file_chunks = []
for file in csv_files:
    with pd.read_csv(file, chunksize = 100000) as reader:
        for chunk in reader:
            #chunk = chunk[filter]
            chunk.drop(
                columns=["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP",
                         "ICMP", "IPv", "LLC"],
                inplace=True
            )
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna()
            file_chunks.append(chunk)

df = pd.concat(file_chunks, ignore_index=True)
labels = df["Label"].map(label_map).values
df.drop("Label", axis = 1, inplace = True)
print("Data read in")

x_train, x_temp, y_train, y_temp = train_test_split(
   df,
   labels,
   test_size = 0.2,
   stratify = labels,
   random_state = 42
)

x_val, x_test, y_val, y_test = train_test_split(
   x_temp,
   y_temp,
   test_size = 0.5,
   stratify = y_temp,
   random_state = 42
)
del x_temp
del y_temp

def objective(params):
  #casting to integer explicitly from float outputs of quniform required
  params['max_depth'] = int(params['max_depth'])
  params['min_child_weight'] = int(params['min_child_weight'])

  model = xgb.XGBClassifier(
     **params,
     n_estimators=500,
     eval_metric='mlogloss',
     early_stopping_rounds=20,
     random_state=42,
     n_jobs=-1,
     device="cuda",
     tree_method="hist",
  )

  model.fit(
      x_train,
      y_train,
      eval_set=[(x_val, y_val)],
      verbose=False
  )

  model.set_params(device="cpu")
  probs = model.predict_proba(x_val)
  loss = log_loss(y_val, probs)
  print(loss)

  return {'loss': loss, 'status': STATUS_OK, 'best_iteration': model.best_iteration}

def optimize_params():
   space = {
       'max_depth': hp.quniform('max_depth', 3, 10, 1),
       'learning_rate': hp.loguniform('learning_rate', np.log(0.01), np.log(0.3)),
       'subsample': hp.uniform('subsample', 0.6, 1.0),
       'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
       'min_child_weight': hp.quniform('min_child_weight', 1, 10, 1),
       'reg_alpha': hp.loguniform('reg_alpha', np.log(1e-5), np.log(10)),
       'reg_lambda': hp.loguniform('reg_lambda', np.log(1e-5), np.log(10)),
   }

   trials = Trials()
   best_params = fmin(
       fn=objective,
       space=space,
       algo=tpe.suggest,
       max_evals=25,
       trials=trials,
       rstate=np.random.default_rng(42),
   )

   best_params['max_depth'] = int(best_params['max_depth'])
   best_params['min_child_weight'] = int(best_params['min_child_weight'])
   print('Best Hyperparameters:', best_params)

   return best_params

best_params = optimize_params()
model = XGBClassifier(**best_params)
model.fit(x_train, y_train)
preds = model.predict(x_test)
#metric calculations
acc = accuracy_score(y_test, preds)
b_acc = balanced_accuracy_score(y_test, preds)
f1 = f1_score(y_test, preds, average=None)
cm = confusion_matrix(y_test, preds)

print("Accuracy:", acc)
print("Balanced Accuracy:", b_acc)
print("F1:", f1)
print(cm)