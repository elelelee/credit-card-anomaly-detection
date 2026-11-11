def competition_metric(y_true, y_pred):
    """ROC AUC (is_fraud에 대한 예측 확률 vs 실제 타깃). docs/competition-spec.md의 정의를 따른다.

    대표 점수는 fold 평균이 아니라 전체 OOF 예측에 대한 AUC 1개다.
    fold별 AUC는 같은 함수를 fold마다 따로 호출해서 구한다.

    검증: 완전 예측(y_pred=y_true)과 상수 예측(전체 평균 또는 다수 클래스)에
    대해 손으로 계산한 값과 일치하는지 확인한 뒤 사용한다.
    이 검증 전까지 CV 점수는 신뢰하지 않는다.
    """
    raise NotImplementedError
