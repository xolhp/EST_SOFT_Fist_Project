# 필요한 라이브러리 import
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder

# 한글 안깨지게
plt.rcParams['font.family'] = 'Malgun Gothic'  
plt.rcParams['axes.unicode_minus'] = False 

# 📁 데이터 불러오기
total_data = pd.read_csv(r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\03.시환님데이터\merged_data_f.csv')
df=pd.DataFrame(total_data)

# 2.1
#categorical_cols = ['요일','지역명','월']
# 2.2
#categorical_cols = ['요일','지역명','월']
# 2.3
categorical_cols = ['요일','월','지역명']

encoder = OneHotEncoder(sparse_output=False)
encoded = encoder.fit_transform(df[categorical_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))

#2.1
#X = pd.concat([df[['휴일여부','여성비율','Total_scaled',,'배송년월일_scaled']], encoded_df], axis=1)
#2.2
#X = pd.concat([df[['휴일여부','Total_scaled','일강수량(mm)_scaled']], encoded_df], axis=1)
#2.3
X = pd.concat([df[['휴일여부','배송년월일_scaled']], encoded_df], axis=1)
y= df['값']

# 하이퍼파라미터 설정
#################################################
random_state = 42
test_size = 0.2
#################################################
n_estimators = 500
max_depth = 40
min_samples_split = 5
min_samples_leaf = 4

# 타겟 지정
y_target = pd.DataFrame(y)

# 학습/테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y_target, test_size=test_size, random_state=random_state)

# 모델 정의 및 학습
model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    random_state=random_state
)
model.fit(X_train, y_train)

# 예측
y_pred = model.predict(X_test)

# ✅ 4가지 평가 지표 계산
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# 출력
print("📊 모델 성능 평가 결과:")
print(f"MAE (평균 절대 오차): {mae:.4f}")
print(f"MSE (평균 제곱 오차): {mse:.4f}")
print(f"RMSE (제곱근 평균제곱오차): {rmse:.4f}")
print(f"R² Score (결정계수): {r2:.4f}")
