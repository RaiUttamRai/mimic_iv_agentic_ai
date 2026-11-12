from sklearn.metrics import(
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

def evaluate_model(model,X_test,y_test):
    predictions= model.predict(X_test)
    probabilities =model.predict_proba(X_test)[:,1]

    results = {
        'accuracy': accuracy_score(y_test,predictions),
        'roc_auc': roc_auc_score(y_test,probabilities),
        'pr_auc': average_precision_score(y_test,probabilities),
        'brier_score': brier_score_loss(y_test,probabilities),
    }

    print('\nModel evaluation')
    print('.....................')

    for metric, value in results.items():
        print(f'{metric}: {value:.4f}')

    print('\nClassification Report')
    print(classification_report(y_test, predictions,zero_division=0))

    print('\nConfusion Matrix')
    print(confusion_matrix(y_test, predictions))

    return results