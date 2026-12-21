# MACRO RADAR v0.2 — 데이터 수집·검증 연구판

기존 오전 4시 이메일과 분리된 연구용 저장소입니다. 실거래 신호가 아닙니다.

## 운영
- Actions → Macro Radar v0.2 research → Run workflow (최초 데이터 검증).
- 예약 실행 목표: 06:35 KST. 기존 이메일 자동화 변경 없음.
- 실행 결과 Artifacts에서 manifest 및 검증 결과 확인. 데이터 오류 시 백테스트 중단.
- FRED_API_KEY는 선택 사항이며 repository secret에만 등록합니다.

## 로컬 실행
```sh
python -m pip install -r requirements.txt
python -m unittest -v test_collect.py
python macro_radar.py --self-test
python collect.py --out data/snapshot
python macro_radar.py --data data/snapshot --out results
```

## 검증 원칙
2006년 이후 코스피, 미국·일본 매크로 데이터 수집. KOSPI 교차검증, 거래일 검증, 출처와 SHA256 기록. BAA10Y는 하이일드와 별도 지표. FRED 최신 빈티지의 시차는 보수적 가정이며 발표 당시 데이터로 전체 검증한 것은 아님. 일본 MOF CSV 및 실제 장기 데이터 확보 여부는 최초 실행에서 확인. 6개 전략의 동일 기간 표본 외 성과 비교. 수익률·최대낙폭·Calmar 및 급락 예측 성능은 실제 데이터 검증 전 미확정. 이메일·실거래 연동 없음.

초기 복구 지점: 저장소 초기화 커밋. 후속 코드 등록 및 실제 데이터 검증이 필요합니다.
