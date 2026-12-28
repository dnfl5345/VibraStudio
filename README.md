# VibraStudio — NI cDAQ 실시간 진동 해석 스위트

NI cDAQ-9189 + NI-9230(IEPE) 가속도계 시스템을 위한 **18채널 실시간 진동 해석** 데스크톱 애플리케이션입니다.
LabVIEW Sound & Vibration Measurement Suite의 핵심 예제(FFT Analysis, Octave Analysis,
Vibration Level, Frequency Response, Envelope Detection, ODS)를 벤치마킹하여
Python(PySide6 + pyqtgraph)으로 구현했습니다.

![Time Series](docs/screenshot_time_series.png)

## 주요 기능

| 탭 | 기능 | LabVIEW 대응 예제 |
|---|---|---|
| **Time Series** | 18채널 실시간 시계열 (Overlay / Stacked) | Cont Acq&Graph |
| **FFT Spectrum** | 윈도우/평균화(Linear·Exponential·Peak-Hold)·오버랩 FFT, RMS/Peak/dB, 가속도→속도(mm/s)→변위(µm) 주파수영역 적분, PSD(g²/Hz), 피크 자동 라벨, 커서 판독 | Zoom FFT / Power Spectrum |
| **Spectrogram** | 롤링 STFT 워터폴 (inferno 컬러맵, dB) | STFT / Waterfall |
| **Octave** | IEC 61260 1/1·1/3 옥타브 밴드 레벨 | Octave Analysis |
| **Envelope** | 대역통과 + Hilbert 포락선 스펙트럼 (베어링 결함 진단) | Envelope Detection |
| **FRF / Coherence** | 기준 채널 대비 H1 전달률(Transmissibility), 위상, Coherence | Frequency Response (SVXMPL) |
| **Impact Test** | 임팩트 해머 모달 시험 — 레벨 트리거(프리트리거) 자동 캡처, Force/Exponential 윈도우, 타격 평균 **H1 FRF + Coherence**, 고유주파수·감쇠비(half-power, 지수윈도우 보정)·모드형상 자동 추출, 더블히트 자동 리젝트, **응답 방향 필터**(X/Y/Z별 모드 분리), **결과 저장**(frf.csv·modes.csv·raw_hits.npz·meta.json·화면 캡처), 외팔보 이론 기반 **최적 타격 위치 가이드**(모드 노드 회피 표시) | Impact Test (SVMS) |
| **ODS / Modes** | 선택 주파수에서의 운전변형형상(ODS)을 **3D 구조 위에 실시간 애니메이션** — 진폭(자기스펙트럼) + 상대위상(크로스스펙트럼), 피크 자동 탐색. 구조는 파라메트릭 템플릿(보/평판/링/원통 — 예: 12노드×2층 원통)으로 빌드하고 채널을 노드·방향(X/Y/Z)에 자동 매핑 | ODS / Modal 측정 |
| **Metrics** | 채널별 RMS·Peak·Crest·Kurtosis·Skew·지배주파수 라이브 테이블, 충격성(베어링 손상 의심) 플래그 | Vibration Level |

| **Trigger** | 대역 레벨 트리거 자동 녹화 — 지정 주파수 대역(밴드패스)의 RMS/Peak 레벨이 문턱을 넘으면 프리트리거 구간을 포함해 자동 녹화(고정 길이 / 조용해질 때까지), 자동 재무장(히스테리시스), IEPE 안정화 중 오트리거 방지, 탭과 무관하게 상시 감시, 이벤트 로그. 외부 가진기 시험 연동용 | Level/Analog Trigger |
| **DAQ Health** | 실시간 수집 점검 — 전달 샘플레이트(공칭 대비 %), 드라이버 백로그, 최장 블록 간격으로 스트림 판정(OK/WARN/FAIL). 입력별 상태(LIVE·QUIET·COMMON·HUM·CLIP·SETTLING·NO DATA)를 **섀시·모듈·BNC 입력 격자**로 표시, 센서 탭 응답 체크(✓), 리포트 저장 | — |

- **다중 섀시**: 같은 링크의 cDAQ-9189 여러 대를 자동 탐색·등록·예약하고 **하나의 동기 태스크**로 수집 (2섀시 × 8모듈 = 48채널 실측 검증, 섀시 간 지연 0.00 ms). 3입력 모듈은 3축 센서(X/Y/Z) 1개로 자동 매핑
- **센서 장착/글로벌 좌표 (Sensor Setup)**: ODS 탭에서 센서별 위치(cm), 인쇄된 X/Y/Z 축이 향하는 글로벌 방향, 설치 기울기, 연결 모듈을 지정. 오른손/왼손 좌표계를 자동 판정하고, 3D 뷰에 센서별 축을 함께 그려 사진과 대조할 수 있음. 리그는 JSON(`rigs/`)으로 저장되고, 녹화 파일에는 채널 맵과 구조가 함께 저장되어 재생 시 그대로 복원됨
- **3D ODS 영상 내보내기 (ODS 탭 → `Export Video…`)**: 녹화 파일에서 **3D 등각 / 정면(X-Z) / 측면(Y-Z) / 탑뷰(X-Y)** 4개 뷰를 동기화한 MP4(H.264)를 만듦. 아래 띠에 스펙트럼(현재 주파수 커서) 또는 시간 파형(현재 시각 커서)
  - 모드: **공진 피크**(자동 탐색한 피크마다 형상 애니메이션) · **지정 주파수** · **주파수 스윕**(한 스케일로 대역을 훑어 공진에서 형상이 커지고 위상이 도는 모습) · **시간 응답**(FFT 적분 변위를 슬로모션으로: 충격 자유진동, 가진 시작 등)
  - 노드별 3D 운동은 노드에 걸린 모든 채널의 전역 방향 벡터로 최소제곱 복원(1·2·3축 모두 가능). 탑뷰에는 각 높이의 궤적(타원)/잔상이 그려짐
  - 센서 맵: 리그를 **물리 채널 기준**으로 녹화 파일에 적용(다른 맵으로 녹화된 파일도 올바른 위치·방향으로 복원) 또는 파일 자체 맵
  - 시간 응답은 축별 저역 차단을 따로 둠: 해머가 센서를 직접 치면 적분 결과에 충격 전후 대칭의 저주파 흔들림이 생기므로, 그 방향에 모드가 없으면 차단 주파수를 올림
  - 명령줄: `VibraStudio.exe --ods-video FILE.npz --rig rigs\cantilever_8triax.json --mode peaks|list|sweep|time ...` (자체 점검: `python tools\check_ods_video.py`)
- **모션 증폭 vs 센서 (ODS 탭 → `Magnify vs Sensors…`)**: 같은 시험을 찍은 카메라 영상(정현 가진)을 위상 기반으로 증폭하고 가속도계와 정량 비교
  - 프레임레이트 자동 검출(조명 깜빡임 앨리어스 중 가진 톤이 보이는 후보; 카메라 메타데이터 오류 대비), 빔·센서 블록 ROI 자동 선택(템플릿 매칭 + 리그 높이에 RANSAC 정합 → px/mm), 가진 주파수 움직임 지도
  - 협대역 위상 증폭(복소 조향 피라미드 5단, 프레임 단위 위상자 누적이라 영상 길이와 무관한 메모리), α 스윕 → 증폭 영상의 실제 이동을 광류로 재측정해 선형성 판정, **권장 α = 선형을 유지하는 최대값**
  - 센서별 비교(화면 오른쪽 = −Y, 위 = +Z; 카메라–DAQ 시간 지연은 복소 이득 1개로 정렬): 진폭비·위상차 표, 요약 그림, 증폭 영상 위에 "가속도계 형상 × α" 위치를 겹친 MP4
  - 명령줄: `VibraStudio.exe --magnify --video V.mp4 --recording R.npz --rig rigs\cantilever_8triax.json --mains 60`
  - **센서 기반 합성 (대화상자의 `Sensor-guided synthesis per frequency`)**: 주파수마다 α = 목표 이동량 ÷ 센서 변위로 정해 `원본 | 영상 증폭 | 센서 기반 합성`을 나란히 만든다
    - 영상 증폭 판정: 증폭 영상의 블록 이동을 다시 재서 센서와 비교(크기 0.8–1.25, 형상 일치 > 0.9)하고, 같은 α를 1.5 Hz 옆에 걸어 잡음만으로 생기는 움직임이 목표의 10 % 미만인지 확인
    - 합성: 형상 u(z) = 평행 이동 + 회전 + 한쪽 고정 보의 굽힘 형상 m개. 계수는 가중 최소제곱, m은 교차검증으로 선택. 정지 프레임을 α·u(z)만큼 변형
    - 센서 + 영상 퓨전(`Sensors + video`, 센서를 4개 미만으로 지정하면 자동): 판정을 통과한 주파수에서만 영상 추적점을 같이 맞춘다. 카메라–DAQ 이득과 카메라 흔들림도 함께 푼다. 지정하지 않은 센서는 결과 검증에 쓴다
    - 카메라 나이퀴스트 위 주파수도 지정 가능(접힌 주파수에서 읽음). 결과: `synthesis_vs_video.mp4`, `synthesis_shapes.png`, JSON의 `synthesis`
    - 명령줄: 위 명령에 `--synth [--synth-freqs 5,18.9,37.8] [--synth-sensors S2,S8] [--synth-source auto|sensors|fusion]`
- **충격 시험도 리그 기준**: Impact Test 탭은 적용된 리그의 센서 위치·축을 쓰고, 구조물 위 센서만 응답으로 사용(여분 입력 제외). 해머 입력은 리그 파일의 `"hammer": {"channel": "cDAQ9189-233EBC6Mod*/ai0", "sensitivity_mv_n": 2.25}`로 지정하면 자동 선택(`*`는 슬롯 무관). 리그가 없으면 탭에 빨간 경고가 뜨고, 저장 결과(`meta.json`)에 리그 이름과 응답 채널별 위치·방향이 기록됨
- **가진기 공진 시험 (Impact Test 탭 → `Resonance test on the shaker…`)**: 충격 시험에서 찾은 모드(주파수·감쇠)를 표로 가져와, 모드마다 정현 정지 가진(dwell) 프로젝트를 만들어 ECON 진동 제어 소프트웨어(VCS 5)로 차례로 실행
  - VCS의 외부 제어(COM)는 시작·정지·프로젝트 열기만 지원하므로, 사용자가 VCS에서 저장한 프로젝트(템플릿)의 프로파일·스케줄 숫자만 바꿔 새 프로젝트(`*.ucn`)를 만든다. 채널 표·감도·한계·제어 설정은 템플릿 그대로
  - 순서: 프로젝트 생성 → VCS가 열고 시작 → **자체 가속도계로 가진대의 실제 주파수·수준 확인**(다르면 즉시 정지) → 위상으로 공진 주파수 추정, 벗어나 있으면 한 번 옮김 → 전 채널 기록 → 정지 → 다음 모드
  - 안전: 쓸 수 있는 수준은 최대 1 g, 어떤 센서든 한계(기본 30 g)를 넘으면 정지, VCS가 요청과 다른 수준을 보고하면 정지
  - 준비: VCS(Vibration Control)를 직접 실행해 Sine 시험을 열어 둔다(관리자 권한 필요). 템플릿은 평탄한 2점 프로파일 + 스케줄에 Dwell 1줄인 Sine 프로젝트. Windows 레지스트리는 건드리지 않음(32비트 PowerShell 중계 + 등록 없는 COM)
  - 결과: `outputs\resonance_날짜_시각\` 에 모드별 `*.ucn`, `*.npz`(전 채널), `resonance.json`. 화면 없이: `python tools\resonance_check.py --template T.ucn --step 46.6:0.03:0.011`
  - **구동 기록 (v1.11.0)**: VCS가 실행한 프로젝트(탐색 스윕, 정지 가진)마다 같은 이름으로 `*.profile.json`(프로파일 꺾임점·한계·스케줄을 숫자로), `*.timeline.csv`(약 0.3초마다 시각, VCS 상태·요구값·제어값·구동 전압, DAQ 샘플 번호, 센서가 본 주파수, 채널별 진폭), `*.npz`(기록 + 첫 샘플의 번호와 시각), `*.spectrum.csv`(정지 가진은 스펙트럼, 스윕은 구동 주파수 대비 응답), `*.png`(한 장 요약)을 남기고, 폴더의 `run_index.csv`가 이들을 한 줄씩 묶음. 타임라인의 `daq_sample`과 기록의 `sample_start`가 같은 카운터라 프로파일·시간·스펙트럼을 나중에 맞출 수 있음. 그림 다시 그리기: `python -m vibrastudio.shaker.runlog 폴더`, 가진기 없이 점검: `python tools\runlog_selftest.py`
  - **변위계 동시 기록 (v1.12.0)**: KEYENCE CL-3000 공초점 변위계가 USB로 연결되어 있으면 정지 가진의 녹화 동안 함께 기록해 `이름.cl3000.npz`(변위 mm, 측정된 표본 속도, 표본 번호, 읽을 때마다의 PC 시각과 DAQ 샘플 번호)로 저장. 설정은 Auto(있으면 기록, 없으면 그냥 진행, 기본값) / On(없으면 가진 전에 중단) / Off. CL-NavigatorN이 설치되어 있어야 하고(그 통신 모듈을 32비트 PowerShell로 중계, 읽기만 함), 기록 중에는 CL-NavigatorN을 닫아 둘 것. 표본화 주기와 필터는 CL-NavigatorN에서 미리 설정. 두 계측기의 시계는 따로라 시각은 수십 ms 안에서만 맞고, 정밀한 맞춤은 신호로 해야 함. 단독 점검: `python tools\cl3000_check.py --seconds 10`
- **재생 시 리그 재적용**: 리그가 적용된 상태에서 다른 센서 맵으로 녹화된 파일을 열면, 물리 채널 기준으로 리그를 적용할지 물음
- **오프라인 섀시 처리**: 등록돼 있지만 응답하지 않는 섀시(분리된 섀시)는 연결 시 자동 제외되고, 옛 설정에 남은 채널은 시작 시 확인 후 제외
- **헤드리스 수집 테스트**: `VibraStudio.exe --livecheck 30` → exe 옆 `livecheck.txt/json` (소스 실행 시 `outputs/`)
- **레코딩**: 스트리밍 중 NPZ(+메타데이터 JSON, 옵션 CSV) 저장
- **채널 맵**: 18채널(9포인트 × X/Z) 기본 템플릿, 하드웨어 자동 탐지, 포인트/방향/위치/감도(mV/g)/기준 채널 편집, JSON 설정 저장/불러오기
- **시뮬레이션 모드**: 하드웨어 없이 캔틸레버 보 모달 응답(5개 모드 + 회전기계 톤 + 베어링 결함 신호)으로 전 기능 시연 가능

![FFT Spectrum](docs/screenshot_fft_spectrum.png)
![ODS](docs/screenshot_ods_modes.png)

## 실행 파일 (권장 — Python 설치 불필요)

```powershell
# 빌드 (개발 PC에서 1회)
powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
```

빌드 결과물 `dist\VibraStudio\VibraStudio.exe` 를 더블클릭하면 바로 실행됩니다.
`dist\VibraStudio` 폴더를 통째로 복사하면 다른 PC에서도 동작합니다
(하드웨어 사용 시 해당 PC에 NI-DAQmx 드라이버만 필요, 시뮬레이션은 아무것도 필요 없음).

## 설치

```powershell
# 1) NI-DAQmx 드라이버 설치 (NI Package Manager) — 시뮬레이션만 쓸 경우 생략 가능
# 2) Python 3.10+ 가상환경
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```

## 실행

```powershell
# 하드웨어 자동 탐지 (없으면 시뮬레이션으로 시작)
.\.venv312\Scripts\python.exe run_app.py

# 시뮬레이션 강제
.\.venv312\Scripts\python.exe run_app.py --simulate
```

1. **Source**에서 Hardware / Simulation 선택 → 샘플링 레이트(NI-9230 최대 12.8 kS/s) 확인
2. **Channels** 카드에서 `Detect HW`로 실제 채널 매핑(현재 4개 센서 연결 시 4채널 자동 인식), 또는 `Default 18ch` 템플릿 사용. 센서 위치(Pos 0~1)·방향(X/Z)·감도(mV/g)·기준(Ref) 채널 설정
3. **▶ Start Streaming** → 탭별 실시간 해석
4. ODS 탭: 스트리밍 상태에서 `Find Peaks` → 피크 선택 → 3D 변형 형상 애니메이션 (`Freeze`로 고정)
5. ODS 3D 구조 빌더: `Shape`(Line/Grid/Circle/Cylinder) 선택 → 파라미터(노드 수·층 수) 입력 →
   `Build Structure` → `Auto-map Channels`(X+Z / X+Y+Z / 단축 매핑). 예: Cylinder, 12 nodes/ring, 2 layers
   = 12노드×2층 원통. 매핑은 채널 테이블의 Pt(노드 id)·Dir 열로 직접 수정 가능하며 Save Config에 함께 저장됨

## 모션 벡터 → 3D ODS 복원 (오프라인 도구)

모션 증폭 장비(RDI Iris M 등)가 출력한 모션 벡터(또는 그 영상)를 입력으로,
ODS 뷰와 같은 원통(cylinder) 노드-링크 구조 위에 3차원 ODS를 복원하고
애니메이션(GIF/MP4)으로 내보내는 헤드리스 도구입니다.

```bash
python tools/ods_from_motion_vectors.py --demo                    # 회전기기(원통)
python tools/ods_from_motion_vectors.py --demo --structure deck   # 교량 상판(grid)
python tools/ods_from_motion_vectors.py --video machine.mp4       # 영상 → optical flow
python tools/ods_from_motion_vectors.py --npz vectors.npz         # 장비 내보내기 데이터

# 실측 예시: 모터 리그 6 Hz 가진 영상. 클립이 시계방향 90° 회전 저장되어
# 있으므로 --rotate 90 으로 바로 세우고, 정지 영역 여러 개로 장면 전체
# 운동(affine)을 제거한 뒤, --check-roi 로 held-out 정지 영역과 비교한다.
python tools/ods_from_motion_vectors.py --video test_vib_6hz.mp4 \
    --rotate 90 --flow-mode direct --detrend affine \
    --roi 135,25,330,330 \
    --ref-roi "0,400,260,600;600,0,690,200;0,0,90,175" \
    --check-roi 430,0,560,70 --out docs/ods_restoration/motor_6hz_checked
# ⚠️ 이 클립은 검사 결과 "복원 불가" 로 판정된다 —
#    아래 「검증」 절과 docs/ods_validation/ 참조.

# 교량 종단간 검증: 합성 교량 영상 생성 → 복원 → 원본 오버레이
python tools/make_bridge_test_video.py bridge_synth.mp4
python tools/ods_from_motion_vectors.py --video bridge_synth.mp4 \
    --structure deck --roi 40,165,600,215 --overlay --overlay-gain 4 \
    --out docs/ods_restoration/bridge_video
```

`--overlay`는 복원된 노드-링크 형상을 단일 스펙트럼 성분으로 프레임별 재구성해
원본 영상 위에 위상 동기로 투영합니다(증폭 배율 화면 표기). 재구성 vs 실측
시계열 상관을 위상 동기 지표로 출력합니다(합성 교량 r=0.988).

### ⚠️ 검증: 복원된 형상이 기계인가 카메라인가

**모델 적합도(R²)는 타당성 지표가 아닙니다.** 원통 모델(스테이션별 병진 +
로킹 + n=2 타원화)이 표현하는 저차 필드는 카메라 회전이 만드는 affine 필드를
그대로 포함하므로, 장면 운동을 덜 제거할수록 R²가 **올라갑니다**. 실측 모터
클립에서 장면 운동 제거 품질을 나쁨→좋음으로 바꾸면 R²는 0.975 → 0.353 으로
떨어지고, 같은 구간에서 held-out 정지 영역 잔차는 3.96 px → 0.33 px 로
좋아집니다. 즉 **가장 옳은 답이 가장 낮은 R²** 를 냅니다.

그래서 두 가지 검사를 제공합니다.

* `--detrend affine` — `--ref-roi` 의 정지 영역들에서 `d = a₀ + a₁x + a₂y`
  를 적합해 프레임 전체에서 뺍니다. 기존의 평균 차감은 offset만 지우고
  기울기를 그대로 남겼는데, 이 클립에서는 그 기울기가 대역 에너지의 83%였고
  정지한 벽·바닥이 기계보다 **더 크게** 움직였습니다. 참조 상자는 `;` 로
  여러 개를 줄 수 있고, 프레임을 가로질러 배치해야 합니다.
* `--check-roi` — `--ref-roi` 에 넣지 않은 정지 영역을 지정하면 기계 대비
  잔차 비를 출력하고, 2배 미만이면 "분리 불가"로 경고합니다.

`tools/ods_synthetic_validation.py` 는 실제 정지 프레임에 **알려진** 변형
형상과 **알려진** 카메라 roll을 주입해 영상을 만들고, 파이프라인이 복원한
결과를 진값 대비 MAC·진폭 이득으로 채점합니다(R²와 달리 카메라 운동을
흡수해서 올릴 수 없는 지표).

```bash
python tools/ods_synthetic_validation.py --base frame.png \
    --machine 135,25,475,330 --amp 2.0 --sweep --shears 0,0.25,0.5,1.0,2.0 \
    --out docs/ods_validation
```

| 장면 운동 | detrend 없음 | 평균만 | **affine** |
|---|---|---|---|
| 0.99 px | MAC 0.860 | 0.939 | **0.975** |
| 1.98 px | MAC 0.611 | 0.831 | **0.965** |
| 3.95 px | MAC 0.268 | 0.741 | **0.920** |
| 7.90 px | MAC 0.060 | 0.717 | 0.640 |

제거하지 않으면 **약 2 px의 장면 운동만으로 형상 충실도가 절반**이 되고
(MAC 0.982 → 0.611), 4 px면 무너집니다(0.268). 실측 모터 클립은 ~2.9 px 입니다.
15개 실행에서 R²와 진값 MAC의 상관은 **r = −0.162** — MAC 0.060(완전히 틀림)이
R² 0.752를, MAC 0.920(거의 맞음)이 R² 0.458을 냅니다.

카메라가 완전히 정지해 MAC 0.982로 형상을 맞추는 경우에도 **진폭은 약 43%
과소 보고**(gain 0.58)됩니다. 절대 진폭은 별도 교정 없이 인용하면 안 됩니다.

### 가속도계 없이 검증하기

`tools/ods_sensorless_validation.py` 는 기준 센서 없이 쓸 수 있는 네 가지
내부 일관성 검사를 제공합니다. 각각 "진짜 변형"과 "잔류 카메라 운동"이
다르게 답하는 질문입니다.

| 검사 | 걸러내는 것 | 필요한 것 |
|---|---|---|
| **static** | 장면 운동 (직접) | 영상 1개 |
| **split-half** | 비정상성·플로우 노이즈 | 영상 1개 |
| **repeat** | 카메라 아티팩트 (거의 결정적) | **독립 녹화 2개** |
| **order** | 축 회전수를 모르는 모든 것 | 영상 1개 + 회전수 |

**repeat** 이 촬영 방식을 바꿀 만한 가치가 있는 검사입니다. 서로 다른 녹화
두 개에서 독립적으로 복원해 MAC을 계산합니다. 카메라 운동은 녹화 간
무상관이지만 기계의 변형 형상은 그렇지 않습니다. **order** 는 회전기기라면
거의 공짜입니다 — 1800 rpm이면 정확히 30.0 Hz이고, 건물 진동·손떨림·롤링
셔터는 축 회전수를 모릅니다.

```bash
python tools/ods_sensorless_validation.py screen *.mp4 --rpm 1800
python tools/ods_sensorless_validation.py pair run1.mp4 run2.mp4 --rpm 1800
```

⚠️ **split-half는 필요조건이지 충분조건이 아닙니다.** 두 반쪽이 같은 카메라를
공유하므로 안정된 카메라 운동은 MAC 1.000으로 통과합니다. 실측 모터 클립이
정확히 그렇습니다.

확보 가능한 영상 목록과 스크리닝 결과:
[docs/ods_validation/CLIPS.md](docs/ods_validation/CLIPS.md).
전체 진단·수치·선행연구: [docs/ods_validation/](docs/ods_validation/),
논문화 가능성 평가: [docs/paper/](docs/paper/).

### ROI 선별 위상 증폭 (CSP 연산량 절감 연구)

`tools/roi_motion_magnify.py` — 비서브샘플링 complex steerable pyramid 기반
위상 증폭을 전체 프레임 vs 자동 ROI(저해상도 대역 파워 사전 스캔 → 최대
핫스팟 bbox → 미러 패딩 증폭 → 코사인 페더 블렌딩) 두 모드로 실행하고 정량
비교합니다. 실측 모터 영상(120fr 600×690, 5–7 Hz, ×15): 전체 384.5 s →
ROI(프레임의 21.7%) 78.9 s로 **4.9× 고속화**, ROI 내부 충실도 r=0.9999
(NRMSE 0.14%). 결과: [docs/ods_restoration/roi_magnify/](docs/ods_restoration/roi_magnify/)

`tools/roi_segment_benchmark.py`는 여기에 **rough segmentation ROI**(SLIC
슈퍼픽셀을 모션 시드에서 색 유사 이웃으로 성장)를 더해 full/bbox/segment
세 전략을 같은 클립에서 비교하고, ROI가 놓친 모션 비율(captured motion
energy)까지 측정합니다. 모터·손 트래킹 두 영상 결과와 해석:
[docs/roi_segment/](docs/roi_segment/) — 요약하면 세그멘테이션은 **포착률을
고치지만(40.7%→63.2%) 속도는 고치지 못합니다**(비용이 마스크 면적이 아니라
그 bounding box에 비례하기 때문).

측정점별 FFT로 지배 주파수의 복소 진폭·위상을 뽑고(spectral ODS), 축방향
스테이션(링)별 최소자승 적합으로 축방향·수직 병진, 단면 로킹(φ), n=2 타원화를
분리해 원통 노드에 전개합니다. 단일 카메라 시점이라 화면 수직(Y) 병진 성분은
관측 불가하며 0으로 둡니다. 결과 예시:
[docs/ods_restoration/](docs/ods_restoration/) — 다만 실측 모터 예시는 위
「검증」 절의 이유로 물리적 해석을 붙이지 않습니다.

교량(`--structure deck`)은 grid 템플릿 위에 스테이션별 수직 굽힘 dZ·종방향
dX·단면 회전 θ를 적합하며, 독립 적합된 θ가 보 이론의 d(dZ)/dx를 따라가는지가
복원의 내부 일관성 지표가 됩니다(데모 r=0.993).

![ODS restoration](docs/ods_restoration/ods_cylinder_restoration.gif)
![Bridge deck ODS restoration](docs/ods_restoration/ods_deck_restoration.gif)

## 아키텍처

```
vibrastudio/
├── config.py          # 채널 맵 / 수집 / 해석 설정 (JSON 직렬화)
├── daq/
│   ├── engine.py      # NI-DAQmx 연속 수집 백엔드, 링버퍼, 스트리밍 스레드
│   └── simulator.py   # 캔틸레버 모달 응답 시뮬레이터 (실시간 페이싱)
├── dsp/
│   └── analysis.py    # StreamingAnalyzer: 평균화 자기/크로스 스펙트럼,
│                      #  PSD, 적분, FRF/Coherence, ODS, 옥타브, 포락선, 메트릭
│   ├── ods_video.py   # 노드 3D 운동 복원, 스펙트럴 ODS 형상, 시간 적분, 영상 프레임
│   ├── magnify.py     # 협대역 위상 증폭, 자동 ROI, fps 검출, α 선형성, 영상-센서 비교
│   ├── fusion.py      # 형상 모델(강체 + 보 굽힘), 센서/영상 가중 최소제곱, 모드 수 교차검증
│   └── synth.py       # 주파수별 α, 영상 증폭 판정, 센서 기반 합성 프레임
├── recorder.py        # 스트림 레코더 (NPZ/CSV, 별도 writer 스레드)
└── ui/
    ├── theme.py       # 다크 테마 (QSS + pyqtgraph)
    ├── panels.py      # 사이드바: 수집/해석/채널/상태 카드
    ├── views.py       # Time/Spectrum/Spectrogram/Octave/Envelope/FRF/Metrics
    ├── ods_view.py    # ODS 애니메이션 뷰
    ├── ods_video_dialog.py / ods_video_render.py  # 3D ODS 영상 내보내기 (4뷰, MP4)
    ├── magnify_dialog.py / magnify_render.py       # 모션 증폭 vs 센서
    └── main_window.py # 엔진-분석기-뷰 배선, GUI 틱(60 ms)
```

**신호 처리 방식** — 수집 스레드가 링버퍼에 적재하면 GUI 틱마다 새 샘플을
`StreamingAnalyzer`에 공급합니다. 분석기는 오버랩 블록 단위로 `Sxx = ⟨|X|²⟩`,
`Sxy = ⟨X*ref·X⟩`(기준 채널 크로스 스펙트럼)를 평균화하며, 표시 시점에
Peak/RMS/PSD/dB 스케일과 윈도우 보정(S1/S2)을 적용하므로 단위를 바꿔도
평균 상태가 유지됩니다. ODS는 자기스펙트럼 진폭 + 크로스스펙트럼 상대위상을
사용하는 표준 spectral-ODS 기법입니다.

## 검증

시뮬레이션 모드 스모크 테스트로 검증되었습니다: 18채널 스트리밍 시작 → 8개 탭
전부 렌더 → ODS 피크 탐색(시뮬레이터 모드 주파수 11.6/29.5/72.9/204/400 Hz 검출)
→ 레코딩 시작/정지 → 정상 종료.

## 레거시 스크립트

초기 테스트 스크립트는 [legacy/](legacy/)로 이동했습니다
(단일 채널 뷰어, 10초 캡처, 캡처 후 모달 분석 GUI).

## 요구 사항

- Windows + NI-DAQmx 런타임 (하드웨어 사용 시)
- Python 3.10+, PySide6, pyqtgraph, numpy, scipy, nidaqmx, matplotlib, imageio-ffmpeg (영상 내보내기), opencv-python-headless (모션 증폭)
