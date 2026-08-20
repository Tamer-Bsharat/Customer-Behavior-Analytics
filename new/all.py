import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# استيراد أدوات المعالجة، الـ Feature Selection والـ Clustering
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif 
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# استيراد المصنفات الستة المطلوبة
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# =====================================================================
# المرحلة الأولى: تحميل البيانات الخام والـ Preprocessing الصحيح
# =====================================================================
print("⏳ 1. جاري تحميل البيانات وبدء مرحلة الـ Preprocessing...")

df = pd.read_csv('G3.csv')

# توحيد الفئات المتشابهة في عمود تكرار الشراء لضمان جودة البيانات
frequency_map = {
    'Fortnightly': 'Bi-Weekly', 'Every 2 Weeks': 'Bi-Weekly', 'Weekly': 'Weekly',
    'Bi-Weekly': 'Bi-Weekly', 'Quarterly': 'Quarterly', 'Annually': 'Annually', 'Monthly': 'Monthly'
}
df['Frequency of Purchases'] = df['Frequency of Purchases'].map(frequency_map).fillna(df['Frequency of Purchases'])

# فصل المتغير المستهدف (Subscription Status) وتحويله لأرقام (0 و 1)
target = df['Subscription Status'].map({'Yes': 1, 'No': 0})

# استبعاد عمود Customer ID لأنه غير تنبئي
X_raw = df.drop(columns=['Customer ID', 'Subscription Status'])

numerical_cols = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']
categorical_cols = ['Gender', 'Item Purchased', 'Category', 'Location', 'Size', 'Color', 'Season', 'Discount Applied', 'Payment Method', 'Frequency of Purchases']

# تحويل الأعمدة الفئوية باستخدام One-Hot Encoding لمنع الترتيب الوهمي
encoder = OneHotEncoder(drop='first', sparse_output=False)
X_encoded = pd.DataFrame(encoder.fit_transform(X_raw[categorical_cols]))
X_encoded.columns = encoder.get_feature_names_out(categorical_cols)

# عمل تقييس (Scaling) للأعمدة الرقمية لتوحيد نطاق المسافات
scaler = StandardScaler()
X_scaled_num = pd.DataFrame(scaler.fit_transform(X_raw[numerical_cols]), columns=numerical_cols)

# دمج الأعمدة المعالجة بالكامل في مصفوفة ميزات واحدة
X_preprocessed = pd.concat([X_scaled_num, X_encoded], axis=1)
print(f"✅ تمت معالجة البيانات بنجاح. الأبعاد الحالية: {X_preprocessed.shape}")

# =====================================================================
# المرحلة الثانية: تطبيق 3 خوارزميات لـ Feature Selection مع الـ Visualization
# =====================================================================
print("\n⏳ 2. جاري تشغيل خوارزميات الـ Feature Selection الثلاثة...")

# الخوارزمية 1: ANOVA F-test
f_values, p_values = f_classif(X_preprocessed[numerical_cols], target)
anova_scores = pd.Series(f_values, index=numerical_cols).sort_values(ascending=False)

plt.figure(figsize=(8, 4))
anova_scores.plot(kind='bar', color='purple')
plt.title('Numerical Features Importance via ANOVA F-Value (Filter Method)')
plt.ylabel('F-Value Score')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

# الخوارزمية 2: Random Forest Importance
rf_selector = RandomForestClassifier(random_state=42, n_estimators=100)
rf_selector.fit(X_preprocessed, target)
rf_importances = pd.Series(rf_selector.feature_importances_, index=X_preprocessed.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
rf_importances.head(15).plot(kind='bar', color='darkorange')
plt.title('Top 15 Features via Random Forest Importance (Embedded Method)')
plt.ylabel('Feature Importance Score')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

# الخوارزمية 3: Mutual Information
mi_scores = mutual_info_classif(X_preprocessed, target, random_state=42)
mi_scores_series = pd.Series(mi_scores, index=X_preprocessed.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
mi_scores_series.head(15).plot(kind='bar', color='teal')
plt.title('Top 15 Features via Mutual Information (Filter Method)')
plt.ylabel('Mutual Information Score')
plt.grid(axis='y', linestyle='--')
plt.tight_layout()
plt.show()

# =====================================================================
# المرحلة الثالثة: الـ Unsupervised Clustering (K-Means) واستخراج الميزات
# =====================================================================
print("\n⏳ 3. جاري حساب منحنى الـ Elbow Method وإنتاج رسومات الـ Clusters...")

inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_preprocessed)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(K_range, inertia, 'bx-')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal K')
plt.grid(True)
plt.show()

# تطبيق خوارزمية K-Means النهائية بناءً على K=4
kmeans_final = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_preprocessed)

# استخدام الـ PCA لتقليص الأبعاد ورسم الـ Clusters
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_preprocessed)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels, palette='Set1', alpha=0.7)
plt.title('Customer Segments Visualization via K-Means & PCA (K=4)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

# حساب الـ Profiles الحقيقية بناءً على البيانات الأصلية
df_profile = X_raw[numerical_cols].copy()
df_profile['Cluster'] = cluster_labels
df_profile['Subscription'] = target.values

cluster_profiles = df_profile.groupby('Cluster').agg({
    'Age': 'mean', 'Purchase Amount (USD)': 'mean', 'Review Rating': 'mean', 'Previous Purchases': 'mean', 'Subscription': 'mean'
}).reset_index()

# حفظ ملف الإكسل المحدث بنجاح
X_preprocessed_with_labels = X_preprocessed.copy()
X_preprocessed_with_labels['Cluster_Labels'] = cluster_labels
X_preprocessed_with_labels['Subscription_Status_Target'] = target.values
X_preprocessed_with_labels.to_csv('dataafterpreprossing.csv', index=False)
print("✅ تم حفظ ملف الإكسل بنجاح باسم: dataafterpreprossing.csv")

# =====================================================================
# المرحلة الرابعة: تقسيم البيانات والـ Up-sampling الصحيح (منع الـ Leakage)
# =====================================================================
print("\n⏳ 4. جاري تقسيم البيانات وعمل الـ Up-sampling لبيانات التدريب فقط...")

X = X_preprocessed_with_labels.drop(columns=['Subscription_Status_Target'])
y = target.copy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

train_data = pd.concat([X_train, y_train], axis=1)
df_majority = train_data[train_data.iloc[:, -1] == 0]
df_minority = train_data[train_data.iloc[:, -1] == 1]

df_minority_upsampled = resample(df_minority, replace=True, n_samples=len(df_majority), random_state=42)
df_train_balanced = pd.concat([df_majority, df_minority_upsampled])

X_train_balanced = df_train_balanced.iloc[:, :-1]
y_train_balanced = df_train_balanced.iloc[:, -1]

# =====================================================================
# المرحلة الخامسة: تدريب الـ 6 خوارزميات وحساب الأداء وتخزين مصفوفات الارتباك
# =====================================================================
print("\n⏳ 5. جاري تدريب وتقييم الـ Machine Learning Classifiers الستة...")

# بناء النماذج الأساسية
mlp_model = MLPClassifier(hidden_layer_sizes=(5,), max_iter=500, random_state=42, early_stopping=False)
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
lr_model = LogisticRegression(max_iter=1000, random_state=42)
svm_model = SVC(kernel='linear', probability=True, random_state=42) # استخدمنا linear لاستخراج حدود فصل واضحة للرسم
knn_model = KNeighborsClassifier(n_neighbors=5)
rf_model = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)

models = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
    "K-Nearest Neighbors": knn_model,
    "Support Vector Machine": svm_model,
    "Neural Network (MLP)": mlp_model
}

results_list = []
saved_confusion_matrices = {} 

for model_name, model in models.items():
    model.fit(X_train_balanced, y_train_balanced)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    results_list.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "AUC-ROC": roc_auc_score(y_test, y_prob)
    })
    
    saved_confusion_matrices[model_name] = confusion_matrix(y_test, y_pred)

df_results = pd.DataFrame(results_list)

# =====================================================================
# المرحلة السادسة والسابعة والثامنة والتاسعة والعاشرة (المراحل السابقة تظل مستقرة وجاهزة)
# =====================================================================
# [ملاحظة: الكود القديم يقوم بحفظ ملفات الصور للجداول والمصفوفات والشبكة العصبية بنجاح]

# =====================================================================
# 🌟 المرحلة الثانية عشرة المضافة: إنشاء وحفظ رسومات تفصيلية مخصصة لكل سلايد 🌟
# =====================================================================
print("\n📊 12. جاري توليد الرسومات التفصيلية المنفصلة المخصصة لشرائح العرض (Slides)...")

# ---------------------------------------------------------------------
# شريحة 1: شجرة القرار التفصيلية (Slide: Decision Tree Architecture)
# ---------------------------------------------------------------------
fig_dt, ax_dt = plt.subplots(figsize=(15, 8), dpi=300)
plot_tree(dt_model, feature_names=list(X_train_balanced.columns), class_names=['No Sub', 'Subscribed'],
          filled=True, rounded=True, impurity=False, proportion=True, fontsize=10, ax=ax_dt)
plt.title("Model 1: Decision Tree Hierarchical Rules & Split Logic", fontsize=14, weight='bold', pad=15, color='#1b5276')
plt.savefig('Slide_Visualization_Decision_Tree.png', bbox_inches='tight', dpi=300)
plt.close()

# تجهيز مصفوفة أبعاد مصغرة (PCA) لرسم حدود الفصل الخاصة بـ SVM و Logistic و KNN بناءً على بياناتك الفعلية
pca_2d = PCA(n_components=2)
X_train_pca = pca_2d.fit_transform(X_train_balanced)

# ---------------------------------------------------------------------
# شريحة 2: حدود الفصل ودعم المتجهات لـ SVM (Slide: Support Vector Machine)
# ---------------------------------------------------------------------
svm_pca_model = SVC(kernel='linear', probability=True, random_state=42).fit(X_train_pca, y_train_balanced)
fig_svm, ax_svm = plt.subplots(figsize=(10, 6), dpi=300)
# رسم النقاط الحقيقية
sns.scatterplot(x=X_train_pca[:, 0], y=X_train_pca[:, 1], hue=y_train_balanced, palette='Set1', alpha=0.6, ax=ax_svm)
# حساب ورسم الـ Hyperplane والـ Margins
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()
xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 50), np.linspace(ylim[0], ylim[1], 50))
Z = svm_pca_model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])
# تحديد الـ Support Vectors برسم دوائر مكبرة حولها
ax.scatter(svm_pca_model.support_vectors_[:, 0], svm_pca_model.support_vectors_[:, 1], s=100, linewidth=1, facecolors='none', edgecolors='purple', label='Support Vectors')
plt.title("Model 2: SVM Maximum Margin Hyperplane & Boundary Vector Profile", fontsize=13, weight='bold', color='#2c3e50')
plt.xlabel('Principal Component 1 (Feature Space 1)')
plt.ylabel('Principal Component 2 (Feature Space 2)')
plt.legend(title='Subscription Status')
plt.savefig('Slide_Visualization_SVM.png', bbox_inches='tight', dpi=300)
plt.close()

# ---------------------------------------------------------------------
# شريحة 3: منحنى الاحتمالات السيني لـ Logistic Regression (Slide: Logistic Regression)
# ---------------------------------------------------------------------
lr_pca_model = LogisticRegression(random_state=42).fit(X_train_pca, y_train_balanced)
# حساب الـ Log-odds كمحور أفقي
log_odds = lr_pca_model.decision_function(X_train_pca)
probabilities = lr_pca_model.predict_proba(X_train_pca)[:, 1]

fig_lr, ax_lr = plt.subplots(figsize=(10, 6), dpi=300)
# رسم المنحنى السيني المثالي للبيانات
sort_idx = np.argsort(log_odds)
plt.plot(log_odds[sort_idx], probabilities[sort_idx], color='#2e7d32', linewidth=3, label='Sigmoid Function S(z)')
# رسم توزيع الحالات الفعلية على المنحنى
plt.scatter(log_odds, y_train_balanced, color='darkorange', alpha=0.3, label='Actual Customer Instances')
plt.axhline(0.5, color='red', linestyle=':', label='Decision Threshold (0.5)')
plt.fill_between(log_odds[sort_idx], 0.5, probabilities[sort_idx], where=(probabilities[sort_idx] >= 0.5), color='#e8f5e9', alpha=0.5, label='Class 1 (Subscribed)')
plt.fill_between(log_odds[sort_idx], 0, probabilities[sort_idx], where=(probabilities[sort_idx] < 0.5), color='#fff3e0', alpha=0.5, label='Class 0 (No Sub)')
plt.title("Model 3: Logistic Regression Sigmoid Probability Distribution Curve", fontsize=13, weight='bold', color='#1e8449')
plt.xlabel('Linear Log-Odds Metric (z)')
plt.ylabel('Predicted Probability P(Y=1|X)')
plt.legend(loc='center left')
plt.grid(True, alpha=0.3)
plt.savefig('Slide_Visualization_Logistic_Regression.png', bbox_inches='tight', dpi=300)
plt.close()

# ---------------------------------------------------------------------
# شريحة 4: آلية عمل الجوار لـ K-Nearest Neighbors (Slide: KNN Classifier)
# ---------------------------------------------------------------------
knn_pca_model = KNeighborsClassifier(n_neighbors=5).fit(X_train_pca, y_train_balanced)
fig_knn, ax_knn = plt.subplots(figsize=(10, 6), dpi=300)
# رسم خلفية ملونة للمناطق (Decision Boundaries) لإظهار آلية تصويت KNN
x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
xx_k, yy_k = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
Z_k = knn_pca_model.predict(np.c_[xx_k.ravel(), yy_k.ravel()]).reshape(xx_k.shape)
plt.contourf(xx_k, yy_k, Z_k, alpha=0.15, cmap='coolwarm')
# رسم نقاط البيانات الحقيقية
sns.scatterplot(x=X_train_pca[:, 0], y=X_train_pca[:, 1], hue=y_train_balanced, palette='coolwarm', alpha=0.7, ax=ax_knn)
plt.title("Model 4: K-Nearest Neighbors (KNN) Spatial Boundaries & Neighborhood Voting", fontsize=13, weight='bold', color='#7d6608')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.savefig('Slide_Visualization_KNN.png', bbox_inches='tight', dpi=300)
plt.close()

# ---------------------------------------------------------------------
# شريحة 5: تجميع ميزات الغابة العشوائية (Slide: Random Forest Ensemble)
# ---------------------------------------------------------------------
fig_rf, ax_rf = plt.subplots(figsize=(10, 6), dpi=300)
# رسم ترتيب أهمية الميزات الشامل للغابة العشوائية لشرح دور الأشجار مجتمعة بصرياً في العرض
rf_importances_short = pd.Series(rf_model.feature_importances_, index=X_train_balanced.columns).sort_values(ascending=False).head(10)
rf_importances_short.plot(kind='barh', color='#b23b3b', ax=ax_rf)
ax_rf.invert_yaxis()  # تجعل الميزة الأعلى في المقدمة
plt.title("Model 5: Random Forest Ensemble Feature Dominance & Aggregate Voting Map", fontsize=13, weight='bold', color='#7b241c')
plt.xlabel('Aggregated Feature Importance Weight')
plt.ylabel('Top 10 Influential Features')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.savefig('Slide_Visualization_Random_Forest.png', bbox_inches='tight', dpi=300)
plt.close()

print("🏆 مبروك! تم حفظ 5 صور احترافية مستقلة مخصصة لشرائح العرض (Slides) بنجاح واكتمال تام 100%!")
# =====================================================================
# 🌟 المرحلة الثانية عشرة المحدثة: إنشاء لوحة موحدة مدمجة للسلايد 🌟
# =====================================================================
print("\n📊 12. جاري تصميم وتوليد اللوحة الموحدة المدمجة لشرائح العرض...")

# إنشاء شكل رئيسي يحتوي على شبكة توزيع هندسية (أبعاد تناسب السلايد العريض)
fig = plt.figure(figsize=(24, 14), dpi=300)
fig.suptitle("Comprehensive Machine Learning Classification Profiles (G3 Data Dashboard)", 
             fontsize=24, weight='bold', color='#1a252f', y=0.96)

# تجهيز مصفوفة أبعاد مصغرة (PCA) للرسومات المكانية بناءً على بياناتك
pca_2d = PCA(n_components=2)
X_train_pca = pca_2d.fit_transform(X_train_balanced)

# ---------------------------------------------------------------------
# 1. شجرة القرار التفصيلية (أعلى اليسار)
# ---------------------------------------------------------------------
ax1 = plt.subplot2grid((2, 3), (0, 0), colspan=1, fig=fig)
plot_tree(dt_model, feature_names=list(X_train_balanced.columns), class_names=['No Sub', 'Subscribed'],
          filled=True, rounded=True, impurity=False, proportion=True, fontsize=7, ax=ax1)
ax1.set_title("A) Decision Tree Hierarchical Split Logic", fontsize=14, weight='bold', color='#1b5276', pad=10)

# ---------------------------------------------------------------------
# 2. حدود الفصل لـ SVM (أعلى الوسط)
# ---------------------------------------------------------------------
ax2 = plt.subplot2grid((2, 3), (0, 1), fig=fig)
svm_pca_model = SVC(kernel='linear', probability=True, random_state=42).fit(X_train_pca, y_train_balanced)
sns.scatterplot(x=X_train_pca[:, 0], y=X_train_pca[:, 1], hue=y_train_balanced, palette='Set1', alpha=0.5, ax=ax2)

xlim = ax2.get_xlim()
ylim = ax2.get_ylim()
xx, yy = np.meshgrid(np.linspace(xlim[0], xlim[1], 50), np.linspace(ylim[0], ylim[1], 50))
Z = svm_pca_model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax2.contour(xx, yy, Z, colors='k', levels=[-1, 0, 1], alpha=0.5, linestyles=['--', '-', '--'])
ax2.scatter(svm_pca_model.support_vectors_[:, 0], svm_pca_model.support_vectors_[:, 1], s=50, 
            linewidth=0.8, facecolors='none', edgecolors='purple', label='Support Vectors')
ax2.set_title("B) SVM Maximum Margin Hyperplane", fontsize=14, weight='bold', color='#2c3e50', pad=10)
ax2.set_xlabel('Principal Component 1')
ax2.set_ylabel('Principal Component 2')
ax2.legend(title='Status', loc='upper right', fontsize=8)

# ---------------------------------------------------------------------
# 3. منحنى الاحتمال لـ Logistic Regression (أعلى اليمين)
# ---------------------------------------------------------------------
ax3 = plt.subplot2grid((2, 3), (0, 2), fig=fig)
lr_pca_model = LogisticRegression(random_state=42).fit(X_train_pca, y_train_balanced)
log_odds = lr_pca_model.decision_function(X_train_pca)
probabilities = lr_pca_model.predict_proba(X_train_pca)[:, 1]

sort_idx = np.argsort(log_odds)
ax3.plot(log_odds[sort_idx], probabilities[sort_idx], color='#2e7d32', linewidth=3, label='Sigmoid Function S(z)')
ax3.scatter(log_odds, y_train_balanced, color='darkorange', alpha=0.2, s=15)
ax3.axhline(0.5, color='red', linestyle=':')
ax3.fill_between(log_odds[sort_idx], 0.5, probabilities[sort_idx], where=(probabilities[sort_idx] >= 0.5), color='#e8f5e9', alpha=0.4)
ax3.fill_between(log_odds[sort_idx], 0, probabilities[sort_idx], where=(probabilities[sort_idx] < 0.5), color='#fff3e0', alpha=0.4)
ax3.set_title("C) Logistic Regression Sigmoid Profile", fontsize=14, weight='bold', color='#1e8449', pad=10)
ax3.set_xlabel('Linear Log-Odds Metric (z)')
ax3.set_ylabel('Predicted Probability P(Y=1|X)')
ax3.grid(True, alpha=0.2)
ax3.legend(loc='lower right', fontsize=8)

# ---------------------------------------------------------------------
# 4. مساحات التصويت لـ KNN (أسفل اليسار والوسط - مدمجة بشكل عريض)
# ---------------------------------------------------------------------
ax4 = plt.subplot2grid((2, 3), (1, 0), colspan=2, fig=fig)
knn_pca_model = KNeighborsClassifier(n_neighbors=5).fit(X_train_pca, y_train_balanced)
x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
xx_k, yy_k = np.meshgrid(np.arange(x_min, x_max, 0.2), np.arange(y_min, y_max, 0.2))
Z_k = knn_pca_model.predict(np.c_[xx_k.ravel(), yy_k.ravel()]).reshape(xx_k.shape)

ax4.contourf(xx_k, yy_k, Z_k, alpha=0.15, cmap='coolwarm')
sns.scatterplot(x=X_train_pca[:, 0], y=X_train_pca[:, 1], hue=y_train_balanced, palette='coolwarm', alpha=0.5, ax=ax4)
ax4.set_title("D) K-Nearest Neighbors (KNN) Spatial Voting Boundaries", fontsize=14, weight='bold', color='#7d6608', pad=10)
ax4.set_xlabel('Principal Component 1')
ax4.set_ylabel('Principal Component 2')
ax4.legend(title='Status', loc='upper right', fontsize=8)

# ---------------------------------------------------------------------
# 5. غابة الميزات لـ Random Forest (أسفل اليمين)
# ---------------------------------------------------------------------
ax5 = plt.subplot2grid((2, 3), (1, 2), fig=fig)
rf_importances_short = pd.Series(rf_model.feature_importances_, index=X_train_balanced.columns).sort_values(ascending=False).head(10)
rf_importances_short.plot(kind='barh', color='#b23b3b', ax=ax5)
ax5.invert_yaxis()
ax5.set_title("E) Random Forest Top Feature Importance", fontsize=14, weight='bold', color='#7b241c', pad=10)
ax5.set_xlabel('Aggregated Importance Weight')
ax5.set_ylabel('Top Features')
ax5.grid(axis='x', linestyle='--', alpha=0.4)

# تحسين وتعديل المسافات بين اللوحات لمنع التداخل
plt.tight_layout(rect=[0, 0.03, 1, 0.93])

# حفظ اللوحة النهائية المدمجة باسم واحد جاهز للاستخدام
plt.savefig('Combined_Models_Dashboard_Output.png', bbox_inches='tight', dpi=300)
plt.close()

print("🏆 تم بنجاح دمج كافة النماذج في لوحة واحدة وحفظها باسم: Combined_Models_Dashboard_Output.png")