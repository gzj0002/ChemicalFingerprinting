# importing dependencies and libraries
import pandas as pd
import numpy as np
import warnings

from scipy.linalg import LinAlgWarning  # Correct import location

# Usage example:
with warnings.catch_warnings():
    warnings.simplefilter("ignore", LinAlgWarning)
    warnings.simplefilter(action='ignore', category=FutureWarning)


# Importing scalers
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

# Importing label encoder
from sklearn.preprocessing import LabelEncoder

# Test train splitter
from sklearn.model_selection import train_test_split

# Importing PCA
from sklearn.decomposition import PCA

# Gridsearch for hypertuning
from sklearn.model_selection import GridSearchCV

# Cross validation to prevent overfitting
from sklearn.model_selection import cross_val_score
from sklearn.metrics import precision_score, recall_score, f1_score

from sklearn.multiclass import OneVsRestClassifier

# Base model (individual models)
# Importing linear classifier models
from sklearn.linear_model import SGDClassifier

# Importing Support Vector Machines classifier model
from sklearn.svm import SVC

# Importing Logistic Regression classifier model
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import RidgeClassifier

# Importing Discriminant Analysis classifier models
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

# Importing KNN Neighbors classifier model
from sklearn.neighbors import KNeighborsClassifier

# Importing Naive Bayes classifier model
from sklearn.naive_bayes import GaussianNB

# Importing Decision Tree classifier model
from sklearn.tree import DecisionTreeClassifier

# Ensemble models
# Importing ensemble classifier models
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier,GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from xgboost import XGBClassifier

from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
import traceback

import json

files = [133,233,333,433,533,633]
ion = '191' 


iterations = 1

# Number of PCA components
n_components = [0.95,0.99,0.999]
# Different types of scaler for data normalization
scalers = {'StandardScaler':StandardScaler(),
           'MinMaxScaler':MinMaxScaler()
          }

# Save results dictionary as JSON
def save_results_to_json(results,file,ion):
    filename = f"OvR_BaseEnsemble_results_{ion}_{file}.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
        
def optimize_model(model_name,model,scaler,n_components,param_grid,features_train,labels_train):
    print(f"      GridSearch for {model_name} ...")
    try:
        model = clone(model)
        pipeline = Pipeline([
            ('scaler',scaler),
            ('pca',PCA(n_components=n_components)),
            ('clf',model)
            ])
        
        pipeline_param_grid = {f'clf__{k}': v for k,v in param_grid.items()}
            # Suppress warnings but capture them if they occur
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", UserWarning)  # Capture collinearity warnings
            gs_clf = GridSearchCV(pipeline, pipeline_param_grid, cv=5, verbose=0,n_jobs=-1)
            gs_clf.fit(features_train, labels_train)
                    
            for warning in w:
                if "Variables are collinear" in str(warning.message):
                    print(f" Skipping {model_name}:collinearity issue")
                    return None  # Skip this model & return None
            # Retrieve best parameters
            return gs_clf.best_estimator_
    
    except Exception as e:
        print(f"Error optimizing {model_name}:{str(e)}")
        traceback.print_exc()
        return None
        
              
        

def confusion_matrix_score(model,features,labels):
    labels_pred = model.predict(features)
    precision = precision_score(labels,labels_pred,zero_division=0,average='macro')
    recall = recall_score(labels,labels_pred,average='macro')
    f1 = f1_score(labels,labels_pred,average='macro')

    return precision, recall, f1


def evaluate_classifiers(model_name, model,
                         features_train, labels_train,
                         features_test, labels_test,
                         features_samples, labels_samples):

    print(f"      Evaluating {model_name} ...")

    try:
        # Fit the model
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", UserWarning)
        
        # Try to transform features of train, test and samples if model is a pipeline
        try:
            if isinstance(model, Pipeline):
                scaler_fitted = model.named_steps.get('scaler', None)
                pca_fitted = model.named_steps.get('pca', None)
                features_train_transformed = features_train.copy()
                features_test_transformed = features_test.copy()
                features_samples_transformed = features_samples.copy()
                
                if scaler_fitted:
                    features_train_transformed = scaler_fitted.transform(features_train_transformed)
                    features_test_transformed = scaler_fitted.transform(features_test_transformed)
                    features_samples_transformed = scaler_fitted.transform(features_samples_transformed)
                if pca_fitted:
                    features_train_transformed = pca_fitted.transform(features_train_transformed)
                    features_test_transformed = pca_fitted.transform(features_test_transformed)
                    features_samples_transformed = pca_fitted.transform(features_samples_transformed)
            else:
                features_train_transformed = features_train
                features_test_transformed = features_test
                features_samples_transformed = features_samples
            
            model.fit(features_train_transformed, labels_train)

            # Skip model if collinearity warning exists
            for warning in w:
                if "Variables are collinear" in str(warning.message):
                    return get_nan_result_dict(model_name)

        except Exception as transform_error:
            print(f"         {model_name} failed during transform: {transform_error}")
            return get_nan_result_dict(model_name)

        # Evaluation metrics
        cross_val = cross_val_score(model, features_train_transformed, labels_train, cv=5, scoring='accuracy').mean()
        test_acc = model.score(features_test_transformed, labels_test)
        sample_acc = model.score(features_samples_transformed, labels_samples)

        test_prec, test_rec, test_f1 = confusion_matrix_score(model, features_test_transformed, labels_test)
        sample_prec, sample_rec, sample_f1 = confusion_matrix_score(model, features_samples_transformed, labels_samples)

        return {
            'name': model_name,
            'cross_validation_score': round(cross_val, 4),
            'test_accuracy': round(test_acc, 4),
            'test_precision': round(test_prec, 4),
            'test_recall': round(test_rec, 4),
            'test_f1_score': round(test_f1, 4),
            'samples_accuracy': round(sample_acc, 4),
            'samples_precision': round(sample_prec, 4),
            'samples_recall': round(sample_rec, 4),
            'samples_f1_score': round(sample_f1, 4),
        }

    except Exception as model_error:
        print(f"         {model_name} failed: {type(model_error).__name__} - {model_error}")
        return get_nan_result_dict(model_name)

def get_nan_result_dict(model_name):
    return {
        'name': model_name,
        'cross_validation_score': np.nan,
        'test_accuracy': np.nan,
        'test_precision': np.nan,
        'test_recall': np.nan,
        'test_f1_score': np.nan,
        'samples_accuracy': np.nan,
        'samples_precision': np.nan,
        'samples_recall': np.nan,
        'samples_f1_score': np.nan,
    }




base_ensemble_classifiers = [
    #-------------Base Models-------------------#
    # 1) Support Vector Machines Classification
    ("SVC_OvR", OneVsRestClassifier(SVC(probability=True, class_weight='balanced', random_state=42)),
        {
            'estimator__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'estimator__max_iter':[int(1e5),int(1e6),int(1e7)],
            'estimator__kernel': ['linear', 'poly', 'rbf'],
            'estimator__degree': [2, 3, 4],
            'estimator__gamma': ['scale', 'auto'],
        }),
    
    # 2) Logistic Regression Classifier
    ("LogisticRegression_OvR", OneVsRestClassifier(LogisticRegression(class_weight='balanced', random_state=42)),
        {
            'estimator__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'estimator__max_iter':[int(1e5),int(1e6),int(1e7)],
            'estimator__solver': ['liblinear', 'saga']
        }),
    
    # 3) Gaussian Naive Bayes Classifier
    ("GaussianNB_OvR", OneVsRestClassifier(GaussianNB()),
        {
            'estimator__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
        }),
    
    # 4) Quadratic Discriminant Analysis Classifier
    ("QDA_OvR", OneVsRestClassifier(QuadraticDiscriminantAnalysis()),
        {
            'estimator__reg_param': [0.0, 0.01, 0.1, 0.2, 0.5, 1.0],
            'estimator__tol':[1e-4,1e-3]
        }),
    # 5) KN Neighbors Classifier
    ("KNN_OvR", OneVsRestClassifier(KNeighborsClassifier()),
        {
            'estimator__n_neighbors': [1, 5, 10],
            'estimator__weights': ['uniform', 'distance'],
            'estimator__metric': ['euclidean', 'manhattan']
        }),
    
    # 6) Decision Tree Classifier
    ("DecisionTree_OvR", OneVsRestClassifier(DecisionTreeClassifier(class_weight='balanced', random_state=42)),
        {
            'estimator__max_depth': [None, 10, 20, 30, 40, 50],
            'estimator__min_samples_split': [2, 5, 10]
        }),
    
    # 7) Stochastic Gradient Descent Classifier
    ("SGD_OvR", OneVsRestClassifier(SGDClassifier(loss='log_loss', random_state=42)),
        {
            'estimator__penalty': ['l2', 'l1', 'elasticnet'],
            'estimator__max_iter':[int(1e5),int(1e6),int(1e7)],
            'estimator__alpha': [0.0001, 0.001, 0.01],
            'estimator__tol': [1e-3, 1e-4, 1e-5]
        }),
    
    #-------------Ensemble Models-------------------#
    # 1) Random Forest Classifier
    ("RandomForest_OvR", OneVsRestClassifier(RandomForestClassifier(class_weight='balanced', random_state=42)),
        {
            'estimator__n_estimators': [10, 100, 200],
            'estimator__max_depth': [None, 10, 20, 30],
            'estimator__min_samples_split': [2, 5, 10]
        }),
    
    # 2) Extra Trees Classifier
    ("ExtraTrees_OvR", OneVsRestClassifier(ExtraTreesClassifier(class_weight='balanced', random_state=42)),
        {
            'estimator__n_estimators': [10, 50, 100, 200],
            'estimator__max_depth': [None, 10, 20, 30],
            'estimator__min_samples_split': [2, 5, 10]
        }),
    
    # 3) Gradient Boosting Classifier
    ("GradientBoosting_OvR", OneVsRestClassifier(GradientBoostingClassifier(random_state=42)),
        {
            'estimator__n_estimators': [50, 100, 200],
            'estimator__learning_rate': [0.01, 0.1, 0.2],
            'estimator__max_depth': [3, 5, 7],
            'estimator__subsample': [0.8, 1.0]
        }),
    
    # 4) AdaBoost Classifier
    ("AdaBoost_OvR", OneVsRestClassifier(AdaBoostClassifier()),
        {
            'estimator__n_estimators': [50, 100, 200],
            'estimator__learning_rate': [0.01, 0.1, 1.0],
        }),
    
    # 5) Bagging Classifier
    ("Bagging_OvR", OneVsRestClassifier(BaggingClassifier(random_state=42)),
        {
            'estimator__n_estimators': [10, 50, 100],
            'estimator__max_samples': [0.5, 0.7, 1.0],
            'estimator__max_features': [0.5, 0.7, 1.0],
        }),
    
    # 6) XGB Classifier
        ("XGBClassifier", XGBClassifier(booster='dart',eval_metric="logloss"),
          {
                  'n_estimators': [50,100,200],
                  'learning_rate': [0.01, 0.1],
                  'max_depth': [3, 5, 7],
                  'subsample': [0.6, 0.8],
                  'colsample_bytree': [0.6, 0.8]
          }
     ) 

]



# Residues data
df_residues =  pd.read_csv("residues_"+str(ion)+"_processed.csv",sep=",",header=None)
X_residues = df_residues.iloc[:,:-1]
y_residues = np.array(df_residues.iloc[:,-1])

for file in files:
    results = []
    print(f"Evaluating for {file} number of samples")
    df_oils = pd.read_csv('oils_'+str(ion)+'_'+str(file)+'_1.csv',sep=",",header=None)

    # Features
    X = df_oils.iloc[:,:-1]

    # Labels
    # Initializaing Label Encoder
    label = LabelEncoder()
    y = np.array(df_oils.iloc[:,-1])
    y = label.fit_transform(y)
    y_residues_transformed = label.transform(y_residues)



    scaling_results = []
    for scaler_name,scaler in scalers.items():
        print(f"   Evaluating for {scaler_name} ...")

        pca_results=[]
        for n_component in n_components:
            print(f"   Evaluating for PCA {n_component}")

            iter_results = []
            for iter in range(iterations):
                print(f"   iteration:{iter+1}")
                X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,shuffle=True)

                optimized_classifiers = []

                for clf_name,clf,param_grid in base_ensemble_classifiers:
                    optimized_clf = optimize_model(clf_name,clf,scaler,n_component,param_grid,X_train,y_train)
                    
                    # Keep only successful models
                    if optimized_clf is not None:
                        # Storing optimized classifiers
                        optimized_classifiers.append((clf_name,optimized_clf))

                if optimized_classifiers:
                    # Soft voting classifier
                    soft_voting_clf = VotingClassifier(estimators=optimized_classifiers,voting="soft")
    
                    # Hard voting classifier
                    hard_voting_clf = VotingClassifier(estimators=optimized_classifiers,voting="hard")
    
                    # Stacking classifier
                    stacking_clf = StackingClassifier(estimators=optimized_classifiers,
                                      final_estimator=RidgeClassifier(),
                                      stack_method='auto',passthrough=False)

                eval_results = [
                    evaluate_classifiers(clf_name,clf,
                                       X_train,y_train,
                                       X_test,y_test,
                                       X_residues,y_residues_transformed) for clf_name,clf in optimized_classifiers
                    ]


                if len(optimized_classifiers)>1:
                    eval_results.extend([
                       evaluate_classifiers("SoftVotingClassifier",soft_voting_clf,X_train,y_train,X_test,y_test,X_residues,y_residues_transformed),
                       evaluate_classifiers("HardVotingClassifier",hard_voting_clf,X_train,y_train,X_test,y_test,X_residues,y_residues_transformed),
                       evaluate_classifiers("StackingClassifier",stacking_clf,X_train,y_train,X_test,y_test,X_residues,y_residues_transformed)
                       ])
                
                    
                iter_results.append({
                    "iteration":iter+1,
                    "iter_results":eval_results
                })
                print()
            # Storing ensemble models used for Voting and Stacking Classifiers for this PCA component
            ensemble_models_PCA = {
                "number_samples": file,
                "scaler": scaler_name,
                "PCA_components": n_component,
                "HardVotingClassifier":[model_name for model_name, _ in optimized_classifiers],
                "SoftVotingClassifier":[model_name for model_name, _ in optimized_classifiers],
                "StackingClassifier":[model_name for model_name, _ in optimized_classifiers],
                }
            ensemble_filename = f"BaseEnsemble_{ion}_{file}_{scaler_name}_PCA_{n_component}.json"
            with open(ensemble_filename,"w") as f:
                json.dump(ensemble_models_PCA,f,indent=4)
                
            
            pca_results.append({
                "PCA_variance":n_component,
                "PCA_results":iter_results
            })
            
        scaling_results.append({
            "scaler":scaler_name,
            "scaler_results":pca_results
        })        

    results.append({
        "number_of_samples":file,
        "results":scaling_results
    })
    save_results_to_json(results,file,ion)
    # Blank print to have space between file sizes
    print("\n"*3)
   
