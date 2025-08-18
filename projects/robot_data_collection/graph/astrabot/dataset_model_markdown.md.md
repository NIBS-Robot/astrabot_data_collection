# 📂 Dataset & Model Directory Structure

---

## 📑 Overview Index (Task ↔ Model Path)

| Category   | Task | Model Path |
|------------|------|------------|
| ☕ Coffee | Stir | `/media/ubuntu/.../model/coffe/stir` |
| ☕ Coffee | Water Pouring | `/media/ubuntu/.../model/coffe/pour_water` |
| ☕ Coffee | Seal | `/media/ubuntu/.../model/coffe/seal_all` |
| ☕ Coffee | Take a Cup & Scan Code to Get Water | `/media/ubuntu/.../model/coffe/grab_code_addwater` |
| 🍽️ Restaurant evt1b (No Skill) | One-Handed Bowl Grabbing | `/media/ubuntu/.../model/restaurant/evt1b/danshouzhuwan` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 1 | `/media/ubuntu/.../model/restaurant/evt1b/yao1shaodouzi` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 2 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman1shaodouzi` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 3 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman4` |
| 🍽️ Restaurant evt1b (No Skill) | Bean Sorting 4 | `/media/ubuntu/.../model/restaurant/evt1b/yaoman4zhuashaozi` |
| 🍽️ Restaurant evt1b (No Skill) | Clean | `/media/ubuntu/.../model/restaurant/evt1b/shuangshoudasao` |
| 🍽️ Restaurant evt1b (Skill) | Cooking 1 | `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice` |
| 🍽️ Restaurant evt1b (Skill) | Cooking 2 | `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice2` |
| 🍽️ Restaurant evt1b (Skill) | Bean Sorting (Skill) | `/media/ubuntu/.../model/restaurant/evt1b/skill/yaoman4zhuashaozi` |
| 🍴 Restaurant evt11 (Skill) | Holding Plates with Both Hands | `/media/ubuntu/.../model/restaurant/evt11/duanpanzi` |
| 🍴 Restaurant evt11 (Skill) | Loading Task 1 | `/media/ubuntu/.../model/restaurant/evt11/shangliao1` |
| 🍴 Restaurant evt11 (Skill) | Loading Task 2 | `/media/ubuntu/.../model/restaurant/evt11/shangliao2` |

---

## ☕ Coffee

### ◽ No Skill  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/coffe`

#### 🌀 Stir  
| Dataset | Description |
|---------|-------------|
| dataset_2025-04-30_16-12-47 | 100 ep, tar |
| dataset_2025-05-06_17-06-53 | 400 ep, tar |
| dataset_2025-05-14_10-43-28 | 300 ep, source+tar |
| dataset_2025-05-19_14-35-35 | 150 ep, source+tar |
| dataset_2025-05-30_14-32-33 | 100 ep, source+tar |
| dataset_2025-05-30_16-23-34 | 100 ep, source+tar |
| dataset_2025-05-30_17-00-28 | 77 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/stir`

---

#### 💧 Water Pouring  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-14_15-59-22 | 150 ep, source+tar |
| dataset_2025-05-23_17-51-44 | 300 ep, tar |

**Model**: `/media/ubuntu/.../model/coffe/pour_water`

---

#### 🔒 Seal  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-19_17-14-55 | 150 ep, source+tar |
| dataset_2025-05-21_11-06-23 | 150 ep, source+tar |
| dataset_2025-05-22_11-16-00 | 130 ep, source+tar |
| dataset_2025-05-26_13-48-47 | 150 ep, source+tar |
| dataset_2025-05-27_10-24-57 | 100 ep, source+tar |
| dataset_2025-05-27_14-07-25 | 100 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/seal_all`

---

#### 🥤 Take a Cup & Scan Code to Get Water  
| Dataset | Description |
|---------|-------------|
| dataset_2025-05-28_17-32-38 | 100 ep, source+tar |
| dataset_2025-05-29_13-52-09 | 100 ep, source+tar |
| dataset_2025-05-29_15-52-50 | 100 ep, source+tar |
| dataset_2025-05-29_18-08-17 | 100 ep, source+tar |
| dataset_2025-05-30_10-52-58 | 50 ep, source+tar |
| dataset_2025-05-30_12-17-24 | 50 ep, source+tar |
| dataset_2025-06-04_10-59-13 | 100 ep, source+tar |

**Model**: `/media/ubuntu/.../model/coffe/grab_code_addwater`

---

## 🍽️ Restaurant

### evt1b (No Skill)  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt1b`

#### 🥣 One-Handed Bowl Grabbing  
| Dataset | Description |
|---------|-------------|
| dataset_2025-06-05_16-11-14 | - |
| dataset_2025-06-06_10-18-25 | - |
| dataset_2025-06-06_11-46-29 | - |
| dataset_2025-06-06_15-39-22 | - |
| dataset_2025-06-06_17-35-05 | - |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/danshouzhuwan`

---

#### 🌱 Bean Sorting  
| Dataset | Description |
|---------|-------------|
| dataset_2025-06-17_16-08-54 | bean_sort1, 300 ep |
| dataset_2025-06-18_09-56-18 | bean_sort2, 300 ep |
| dataset_2025-06-19_14-14-27 | bean_sort2, 200 ep |
| dataset_2025-06-20_09-59-58 | bean_sort3, 100 ep |
| dataset_2025-06-23_10-23-53 | bean_sort3, 100 ep |
| dataset_2025-06-25_14-39-53 | source50 |
| dataset_2025-06-26_10-08-20 | source50 |
| dataset_2025-06-26_17-50-09 | bean_sort4, 100 ep |
| dataset_2025-06-30_10-11-14 | bean_sort4, 200 ep |
| dataset_2025-07-03_09-38-45 | bean_sort4, 200 ep |

**Models**:  
- bean_sort1 → `/media/ubuntu/.../model/restaurant/evt1b/yao1shaodouzi`  
- bean_sort2 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman1shaodouzi`  
- bean_sort3 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman4`  
- bean_sort4 → `/media/ubuntu/.../model/restaurant/evt1b/yaoman4zhuashaozi`  

---

#### 🧹 Clean  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-04_11-14-51 | 340 ep |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/shuangshoudasao`

---

### evt1b (Skill)

#### 🍳 Cooking  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-10_14-45-21 | 440 ep, gripper=1 |
| dataset_2025-07-14_11-56-46 | 500 ep |

**Models**:  
- `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice`  
- `/media/ubuntu/.../model/restaurant/evt1b/skill/service_rice2`

---

#### 🌱 Bean Sorting (Skill)  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-17_09-06-21 | 173 ep |
| dataset_2025-07-22_14-38-26 | 188 ep |

**Model**: `/media/ubuntu/.../model/restaurant/evt1b/skill/yaoman4zhuashaozi`

---

## 🍴 evt11 (Skill)  
Path: `/media/ubuntu/fc5d16ee-1ff6-413b-af69-a0bc3e62a042/restaurant/robot_evt11`

#### 🍽️ Holding Plates with Both Hands  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-07_14-17-46 | 300 ep, gripper fail |
| dataset_2025-07-10_10-41-55 | 100 ep, gripper fail |

**Model**: `/media/ubuntu/.../model/restaurant/evt11/duanpanzi`

---

#### 📦 Loading Task  
| Dataset | Description |
|---------|-------------|
| dataset_2025-07-25_10-55-19 | 150 ep |
| dataset_2025-07-28_13-28-35 | 200 ep |

**Models**:  
- Task1 → `/media/ubuntu/.../model/restaurant/evt11/shangliao1`  
- Task2 → `/media/ubuntu/.../model/restaurant/evt11/shangliao2`  

---
