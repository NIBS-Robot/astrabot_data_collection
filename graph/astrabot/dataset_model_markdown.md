## 

### coffe

#### no skill

/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/coffe

- stir：
  - stir/dataset_2025-04-30_16-12-47 （100 episode，tar）
  - stir/dataset_2025-05-06_17-06-53 （400 episode，tar）
  - stir/dataset_2025-05-14_10-43-28 （300 episode，source+tar）
  - stir/dataset_2025-05-19_14-35-35 （150 episode，source+tar）
  - stir/dataset_2025-05-30_14-32-33 （100 episode，source+tar）
  - stir/dataset_2025-05-30_16-23-34 （100 episode，source+tar）
  - stir/dataset_2025-05-30_17-00-28 （77 episode，source+tar）

- Water_pouring：
  - daoshui/dataset_2025-05-14_15-59-22 （150 episode，source+tar）
  - daoshui/dataset_2025-05-23_17-51-44 （300 episode，tar）

- seal：
  - fengkou/dataset_2025-05-19_17-14-55 （150 episode，source+tar）
  - fengkou/dataset_2025-05-21_11-06-23 （150 episode，source+tar）
  - fengkou/dataset_2025-05-22_11-16-00 （130 episode，source+tar）
  - fengkou/dataset_2025-05-26_13-48-47 （150 episode，source+tar）
  - fengkou/dataset_2025-05-27_10-24-57 （100 episode，source+tar）
  - fengkou/dataset_2025-05-27_14-07-25 （100 episode，source+tar）

- Take a cup and scan the code to get water：
  - qubei_saoma_daoshui/dataset_2025-05-28_17-32-38 （100 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-05-29_13-52-09 （100 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-05-29_15-52-50 （100 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-05-29_18-08-17 （100 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-05-30_10-52-58 （50 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-05-30_12-17-24 （50 episode，source+tar）
  - qubei_saoma_daoshui/dataset_2025-06-04_10-59-13 （100 episode，source+tar）

---

### restaurant

#### no skill

/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt1b

- One handed bowl grabbing：
  - other/danshouzhuawan/dataset_2025-06-05_16-11-14
  - other/danshouzhuawan/dataset_2025-06-06_10-18-25
  - other/danshouzhuawan/dataset_2025-06-06_11-46-29
  - other/danshouzhuawan/dataset_2025-06-06_15-39-22
  - other/danshouzhuawan/dataset_2025-06-06_17-35-05

- Bean_Sorting：
  - chucan/fencai/fendouzi/dataset_2025-06-17_16-08-54 （bean_sort1 300 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-18_09-56-18 （bean_sort2 300 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-19_14-14-27 （bean_sort2 200 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-20_09-59-58 （bean_sort3 100 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-23_10-23-53 （bean_sort3 100 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-25_14-39-53 （source50）
  - chucan/fencai/fendouzi/dataset_2025-06-26_10-08-20 （source50）
  - chucan/fencai/fendouzi/dataset_2025-06-26_17-50-09 （bean_sort4 100 episode）
  - chucan/fencai/fendouzi/dataset_2025-06-30_10-11-14 （bean_sort4 200 episode）
  - chucan/fencai/fendouzi/dataset_2025-07-03_09-38-45 （bean_sort4 200 episode）

- clean：
  - other/dasao/dataset_2025-07-04_11-14-51 （340 episode）

#### skill

- Cooking：
  - chucan/dafan/skill/dataset_2025-07-10_14-45-21 （440 episode，gripper status 1）
  - chucan/dafan/skill/dataset_2025-07-14_11-56-46 （500 episode）

- bean_sort：
  - chucan/fencai/skill/dataset_2025-07-17_09-06-21 （173 episode）
  - chucan/fencai/skill/dataset_2025-07-22_14-38-26 （188 episode）

---

## evt11 

### skill

/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt11

- Holding plates with both hands：
  - other/duanpanzi/dataset_2025-07-07_14-17-46 （300 episode，source gripper fail）
  - other/duanpanzi/dataset_2025-07-10_10-41-55 （100 episode，source gripper fail）

- Loading task：
  - beiliao/shangliao/dataset_2025-07-25_10-55-19 （150 episode）
  - beiliao/shangliao/dataset_2025-07-28_13-28-35 （200 episode）
  
  
  
  Model directory structure
☕ Coffe

  stir：
        /model/coffe/stir

  Water_pouring：
        /model/coffe/pour_water

  seal：
        /model/coffe/seal_all

  Take a cup and scan the code to get water：
        /model/coffe/grab_code_addwater

🍽️ Restaurant
evt1b

  One handed bowl grabbing：
        /model/restaurant/evt1b/danshouzhuwan

  bean_sort：
        bean_sort1：/model/restaurant/evt1b/yao1shaodouzi
        bean_sort2：/model/restaurant/evt1b/yaoman1shaodouzi
        bean_sort3：/model/restaurant/evt1b/yaoman4
        bean_sort4：/model/restaurant/evt1b/yaoman4zhuashaozi

  clean：
        /model/restaurant/evt1b/shuangshoudasao

  cooking（skill）：
        /model/restaurant/evt1b/skill/service_rice
        /model/restaurant/evt1b/skill/service_rice2

  bean_sort（skill）：
        /model/restaurant/evt1b/skill/yaoman4zhuashaozi

evt11

  Holding plates with both hands：
        /model/restaurant/evt11/duanpanzi

  Loading box task：
        Loading box task1：/model/restaurant/evt11/shangliao1
        Loading box task2：/model/restaurant/evt11/shangliao2


