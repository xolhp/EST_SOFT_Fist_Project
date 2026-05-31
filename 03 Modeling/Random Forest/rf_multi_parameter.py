# 📦 필요한 라이브러리 import
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import PowerTransformer
import time
import datetime

# 📁 데이터 불러오기
total_data = pd.read_csv(r'C:\Users\오기태\Desktop\AI 교육\1차 프로젝트\02. 발표자료 데이터셋\03.시환님데이터\merged_data_f.csv')
df=pd.DataFrame(total_data)

# 2.1
#categorical_cols = ['요일','지역명','월']
# 2.2
#categorical_cols = ['요일','지역명','월']
# 2.3
#categorical_cols = ['요일','월','지역명']

encoder = OneHotEncoder(sparse_output=False)
encoded = encoder.fit_transform(df[categorical_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))

#2.1
#X = pd.concat([df[['휴일여부','여성비율','Total_scaled',,'배송년월일_scaled']], encoded_df], axis=1)
#2.2
#X = pd.concat([df[['휴일여부','Total_scaled','일강수량(mm)_scaled']], encoded_df], axis=1)
#2.3
#X = pd.concat([df[['휴일여부','일강수량(mm)_scaled','배송년월일_scaled']], encoded_df], axis=1)

y= df['값']

# 학습/테스트 분할
test_size = 0.2
random_state = 42
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

# 📌 기준 하이퍼파라미터
default_params = {
    'n_estimators': 100,
    'max_depth': 20,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
}

# 결과 저장용 함수
def evaluate_model(params, label):
    model = RandomForestRegressor(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        min_samples_split=params['min_samples_split'],
        min_samples_leaf=params['min_samples_leaf'],
        random_state=random_state
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
# y_pred_original = y_scaler.inverse_transform(y_pred.reshape(-1, 1))
# y_test_original = y_scaler.inverse_transform(y_test.reshape(-1, 1))
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    return [label, params['n_estimators'], params['max_depth'], params['min_samples_split'], params['min_samples_leaf'], mae, mse, rmse, r2]

# 반복할 파라미터
n_estimators_list = [150, 200, 250, 300, 350, 400, 450, 500]
max_depth_list = [30, 40, 50, 60, 70, 80, 90, None]
min_samples_split_list = [5, 10, 20, 30, 40, 50, 60, 70]
min_samples_leaf_list = [4, 8, 16, 32, 64, 128, 256, 512]

results = []
total_steps = len(n_estimators_list) + len(max_depth_list) + len(min_samples_split_list) + len(min_samples_leaf_list)
current_step = 0

start_time = time.time()

# 1️⃣ 트리 개수만 변경
for n in n_estimators_list:
    current_step += 1
    progress = (current_step / total_steps) * 100
    print(f"진행 중... {progress:.1f}% - 트리개수 {n}")
    p = default_params.copy()
    p['n_estimators'] = n
    results.append(evaluate_model(p, f'트리개수_{n}'))

# 2️⃣ 트리 깊이만 변경
for d in max_depth_list:
    current_step += 1
    progress = (current_step / total_steps) * 100
    print(f"진행 중... {progress:.1f}% - 트리깊이 {d}")
    p = default_params.copy()
    p['max_depth'] = d
    results.append(evaluate_model(p, f'트리깊이_{d}'))

# 3️⃣ 내부 노드 최소 샘플 수 변경
for s in min_samples_split_list:
    current_step += 1
    progress = (current_step / total_steps) * 100
    print(f"진행 중... {progress:.1f}% - 내부샘플 {s}")
    p = default_params.copy()
    p['min_samples_split'] = s
    results.append(evaluate_model(p, f'내부샘플_{s}'))

# 4️⃣ 리프 노드 최소 샘플 수 변경
for l in min_samples_leaf_list:
    current_step += 1
    progress = (current_step / total_steps) * 100
    print(f"진행 중... {progress:.1f}% - 리프샘플 {l}")
    p = default_params.copy()
    p['min_samples_leaf'] = l
    results.append(evaluate_model(p, f'리프샘플_{l}'))

# 📊 결과 정리
result_df = pd.DataFrame(results, columns=[
    '조정항목', '트리개수', '트리깊이', '내부샘플', '리프샘플', 'MAE', 'MSE', 'RMSE', 'R2'
])

# 💾 엑셀로 저장
now = datetime.datetime.now().strftime('%y%m%d%H%M')
save_path = f"C:\\Users\\오기태\\Desktop\\AI 교육\\1차 프로젝트\\01.코딩모음\\성능결과 저장폴더\\랜포_다중파라미터변경_{now}.xlsx"
result_df.to_excel(save_path, index=False)

print("\n✅ 모든 학습 완료 및 엑셀 저장 완료!")
print(f"⏱️ 총 소요 시간: {time.time() - start_time:.2f}초")
