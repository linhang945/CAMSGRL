import os
import random
import numpy as np
from dataclasses import dataclass

@dataclass
class case_feat:

    # static
    num_jobs: int = None
    num_mas: int = None

    # dynamic
    opes_per_job_min: int = None
    opes_per_job_max: int = None
    mas_per_ope_min: int = None
    mas_per_ope_max: int = None
    proctime_per_ope_min: int = None
    proctime_per_ope_max: int = None


class CaseGenerator:
    def __init__(self, num_jobs, num_mas, type=None):

        self.num_jobs = num_jobs
        self.num_mas = num_mas


        self.low_bound_range = (0.7, 0.9)   # Lower Bound 
        self.high_bound_range = (1.1, 1.3)  # Upper Bound



        self.opes_per_job_min = 5
        self.opes_per_job_max = 6

        if self.num_mas <= 5:
            flex_ratio = 0.5   
            cap_val = 3
        elif self.num_mas <= 10:
            flex_ratio = 0.5   
            cap_val = 5
        else:
            flex_ratio = 0.4  
            cap_val = 8       
            
        
        # 2. Calculate the final Min and Max
        # Lower Limit: 10% of the total, but no less than 2 (to ensure flexibility)
        self.mas_per_ope_min = max(2, round(self.num_mas * 0.2))

        # Upper Bound: The flex_ratio of the total, but it cannot exceed cap_val and must be >= min
        calculated_max = round(self.num_mas * flex_ratio)
        self.mas_per_ope_max = max(self.mas_per_ope_min, min(cap_val, calculated_max))


        self.proctime_per_ope_min = 40 # Minimum average processing time
        self.proctime_per_ope_max = 60 # Maximum average processing time
        self.proctime_dev = 0.2 # Deviation of processing time

        
        if type == 'high':
            self.type = 'high'
            self.mas_per_ope_min = round(self.num_mas * 0.6)
            self.mas_per_ope_max = round(self.num_mas * 0.8)
            self.proctime_dev = 0.4

        elif type == 'low':
            self.type = 'low'
            self.mas_per_ope_min = round(self.num_mas * 0.2)
            self.mas_per_ope_max = round(self.num_mas * 0.4)
            self.proctime_dev = 0.2
        else:
            self.type = None
        

        self.feat = case_feat(num_jobs=self.num_jobs, num_mas=self.num_mas,
                              opes_per_job_min=self.opes_per_job_min, opes_per_job_max=self.opes_per_job_max,
                              mas_per_ope_min=self.mas_per_ope_min, mas_per_ope_max=self.mas_per_ope_max,
                              proctime_per_ope_min=self.proctime_per_ope_min, proctime_per_ope_max=self.proctime_per_ope_max)


    def update_feat(self, num_jobs, num_mas, opes_per_job_min, opes_per_job_max, mas_per_ope_min, mas_per_ope_max, proctime_per_ope_min, proctime_per_ope_max):

        self.num_jobs = num_jobs
        self.num_mas = num_mas
        self.opes_per_job_min = opes_per_job_min
        self.opes_per_job_max = opes_per_job_max
        self.mas_per_ope_min = mas_per_ope_min
        self.mas_per_ope_max = mas_per_ope_max
        self.proctime_per_ope_min = proctime_per_ope_min
        self.proctime_per_ope_max = proctime_per_ope_max

        self.feat = case_feat(num_jobs=num_jobs, num_mas=num_mas,
                              opes_per_job_min=opes_per_job_min, opes_per_job_max=opes_per_job_max,
                              mas_per_ope_min=mas_per_ope_min, mas_per_ope_max=mas_per_ope_max,
                              proctime_per_ope_min=proctime_per_ope_min, proctime_per_ope_max=proctime_per_ope_max)


    def get_nums_opes(self):
        return [random.randint(self.feat.opes_per_job_min, self.feat.opes_per_job_max) for _ in range(self.num_jobs)]

    def get_num_mas(self, nums_opes):
        num_mas = [random.randint(self.feat.mas_per_ope_min, self.feat.mas_per_ope_max) for _ in range(int(sum(nums_opes)))]
        complexity_index = np.sum(num_mas) / np.sum(nums_opes)
        num_mas = np.split(num_mas, np.cumsum(nums_opes)[:-1])
        num_mas = [list(sample) for sample in num_mas]
        return num_mas, complexity_index

    def get_proc_time_mean(self, nums_opes):
        proc_times_mean = [random.randint(self.proctime_per_ope_min, self.proctime_per_ope_max) for _ in range(sum(nums_opes))]
        proc_times_mean = np.split(proc_times_mean, np.cumsum(nums_opes)[:-1])
        proc_times_mean = [list(sample) for sample in proc_times_mean]
        return proc_times_mean


    def get_fuzzy_actual(self, fuzzy_low, fuzzy_mid, fuzzy_high):
    
        dynamic_threshold = random.uniform(0.1, 0.9)

        # dynamic_threshold = 0.1

        # Ensure the boundaries are valid (to prevent exceptions where "low" is greater than "high")
        low = min(fuzzy_low, fuzzy_mid)
        high = max(fuzzy_high, fuzzy_mid)
        
        if random.random() < dynamic_threshold:
            # Triangular Distribution: Samples within the range [low, high], with the highest probability for values closest to fuzzy_mid
            val = random.triangular(low, high, fuzzy_mid)
        else:
            # Uniform Distribution: Completely random sampling within the range
            val = random.uniform(low, high)
            
        return round(val)

    def generate_case(self, batch_size, type, gen_path=None):

        ## if gen_path is not None, then the case will be generated in gen_path
        ## else the case will be generated in data_train_path, data_dev_path, data_test_path
        type_case = f'{self.feat.num_jobs}_{self.feat.num_mas}'
        case_path = "./data/" + type_case
        # check weather the case_path exists
        if not os.path.exists(case_path):
            os.mkdir(case_path)

        nums_opes = [random.randint(self.feat.opes_per_job_min, self.feat.opes_per_job_max) for _ in range(self.feat.num_jobs)]
        proc_times_mean = self.get_proc_time_mean(nums_opes)
        nums_mas, complexity_index = self.get_num_mas(nums_opes)
        mas_candi = list(range(self.feat.num_mas))


        if type == 'train':
            for _ in range(batch_size):
                CASE = []
                for j in range(self.feat.num_jobs):
                    case_j = []
                    nums_opes_of_j = nums_opes[j]
                    case_j.append(nums_opes_of_j)
                    for o in range(nums_opes_of_j):
                        num_mas_of_o = nums_mas[j][o]
                        mas_of_o = sorted(random.sample(mas_candi, num_mas_of_o))
                        case_j.append(num_mas_of_o)
                        proc_times_low_bound = max(self.proctime_per_ope_min, round(proc_times_mean[j][o] * (1 - self.proctime_dev)) )
                        proc_times_high_bound = min(self.proctime_per_ope_max, round(proc_times_mean[j][o] * (1 + self.proctime_dev)) )
                        proc_times_candi = [random.randint(proc_times_low_bound, proc_times_high_bound) for _ in range(num_mas_of_o)]


                        for m in range(num_mas_of_o):
                            mac = mas_of_o[m]
                            fuzzy_mid = proc_times_candi[m]

                            current_low_rate = random.uniform(*self.low_bound_range)
                            current_high_rate = random.uniform(*self.high_bound_range)
                            # fuzzy_low = max(self.proctime_per_ope_min, round(fuzzy_mid * current_low_rate))  
                            # fuzzy_high = min(self.proctime_per_ope_max, round(fuzzy_mid * current_high_rate))  
                            fuzzy_low = round(fuzzy_mid * current_low_rate)
                            fuzzy_high = round(fuzzy_mid * current_high_rate)
                            fuzzy_actual = self.get_fuzzy_actual(fuzzy_low, fuzzy_mid, fuzzy_high)

                            case_j.append(mac)
                            case_j.append(fuzzy_low)
                            case_j.append(fuzzy_mid)
                            case_j.append(fuzzy_high)
                            case_j.append(fuzzy_actual)
                        
                    CASE.append(case_j)
                CASE.insert(0, [self.feat.num_jobs, self.feat.num_mas, complexity_index])

                with open(f'{case_path}/{self.feat.num_jobs}_{self.feat.num_mas}_{"{:03d}".format(_)}.txt', 'w') as file:
                    for sublist in CASE:
                        line = ' '.join(map(str, sublist))
                        file.write(line + '\n')

        else:
            for _ in range(batch_size):
                nums_opes = [random.randint(self.feat.opes_per_job_min, self.feat.opes_per_job_max) for _ in range(self.feat.num_jobs)]
                proc_times_mean = self.get_proc_time_mean(nums_opes)
                nums_mas, complexity_index = self.get_num_mas(nums_opes)
                mas_candi = list(range(self.feat.num_mas))

                CASE = []
                for j in range(self.feat.num_jobs):
                    case_j = []
                    nums_opes_of_j = nums_opes[j]
                    case_j.append(nums_opes_of_j)
                    for o in range(nums_opes_of_j):
                        num_mas_of_o = nums_mas[j][o]
                        mas_of_o = sorted(random.sample(mas_candi, num_mas_of_o))
                        case_j.append(num_mas_of_o)
                        proc_times_low_bound = max(self.proctime_per_ope_min, round(proc_times_mean[j][o] * (1 - self.proctime_dev)) )
                        proc_times_high_bound = min(self.proctime_per_ope_max, round(proc_times_mean[j][o] * (1 + self.proctime_dev)) )
                        proc_times_candi = [random.randint(proc_times_low_bound, proc_times_high_bound) for _ in range(num_mas_of_o)]
                            
                        for m in range(num_mas_of_o):
                            mac = mas_of_o[m]
                            fuzzy_mid = proc_times_candi[m]

                            current_low_rate = random.uniform(*self.low_bound_range)
                            current_high_rate = random.uniform(*self.high_bound_range)
                            fuzzy_low = round(fuzzy_mid * current_low_rate)
                            fuzzy_high = round(fuzzy_mid * current_high_rate)
                            fuzzy_actual = self.get_fuzzy_actual(fuzzy_low, fuzzy_mid, fuzzy_high)

                            case_j.append(mac)
                            case_j.append(fuzzy_low)
                            case_j.append(fuzzy_mid)
                            case_j.append(fuzzy_high)
                            case_j.append(fuzzy_actual)
                            # case_j.append(mac)
                            # case_j.append(proc_time)
                    CASE.append(case_j)
                CASE.insert(0, [self.feat.num_jobs, self.feat.num_mas, complexity_index])

                if self.type is not None:
                    with open(f'{case_path}/{self.feat.num_jobs}_{self.feat.num_mas}_{self.type}_{"{:03d}".format(_)}.txt', 'w') as file:
                        for sublist in CASE:
                            line = ' '.join(map(str, sublist))
                            file.write(line + '\n')
                else:
                    with open(f'{case_path}/{self.feat.num_jobs}_{self.feat.num_mas}_{"{:03d}".format(_)}.txt', 'w') as file:
                        for sublist in CASE:
                            line = ' '.join(map(str, sublist))
                            file.write(line + '\n')


class StabilityGenerator(CaseGenerator):
    """
    A generator specifically designed for stability analysis.
    """
    
    def generate_stability_set(self, set_id, num_realizations, gen_path):
        """
        set_id: The number of this set of stability tests
        num_realizations: The number of different sampling instances to generate under the same fuzzy constraint
        gen_path: Storage path
        """
        type_case = f'{self.feat.num_jobs}_{self.feat.num_mas}_stability'
        case_path = os.path.join(gen_path, type_case, f"{self.feat.num_jobs}_{self.feat.num_mas}_{set_id}")
        
        if not os.path.exists(case_path):
            os.makedirs(case_path, exist_ok=True)

        # --- Step 1: Generate the "Fuzzy Template" ---
        # Determine the number of processes, available machines, and approximate time frames. These are fixed in this set of examples.
        nums_opes = [random.randint(self.feat.opes_per_job_min, self.feat.opes_per_job_max) for _ in range(self.feat.num_jobs)]
        proc_times_mean = self.get_proc_time_mean(nums_opes)
        nums_mas, complexity_index = self.get_num_mas(nums_opes)
        mas_candi = list(range(self.feat.num_mas))

        # Pre-construct the entire fuzzy constraint structure
        template_CASE = []
        for j in range(self.feat.num_jobs):
            job_struct = {
                'num_opes': nums_opes[j],
                'opes_data': []
            }
            for o in range(nums_opes[j]):
                num_mas_of_o = nums_mas[j][o]
                mas_of_o = sorted(random.sample(mas_candi, num_mas_of_o))
                
                proc_times_low_bound = max(self.proctime_per_ope_min, round(proc_times_mean[j][o] * (1 - self.proctime_dev)))
                proc_times_high_bound = min(self.proctime_per_ope_max, round(proc_times_mean[j][o] * (1 + self.proctime_dev)))
                proc_times_candi = [random.randint(proc_times_low_bound, proc_times_high_bound) for _ in range(num_mas_of_o)]
                
                ope_data = []
                for m in range(num_mas_of_o):
                    fuzzy_mid = proc_times_candi[m]
                    current_low_rate = random.uniform(*self.low_bound_range)
                    current_high_rate = random.uniform(*self.high_bound_range)
                    fuzzy_low = round(fuzzy_mid * current_low_rate)
                    fuzzy_high = round(fuzzy_mid * current_high_rate)
                    
                    # Store the fuzzy boundaries, not the actual values
                    ope_data.append({
                        'mac': mas_of_o[m],
                        'low': fuzzy_low,
                        'mid': fuzzy_mid,
                        'high': fuzzy_high
                    })
                job_struct['opes_data'].append(ope_data)
            template_CASE.append(job_struct)

        # --- Step 2：Generate Multiple Samples Based on a Template (Realizations) ---
        for r_id in range(num_realizations):
            final_CASE = []
            final_CASE.append([self.feat.num_jobs, self.feat.num_mas, complexity_index])
            
            for j_idx, job in enumerate(template_CASE):
                line = [job['num_opes']]
                for ope in job['opes_data']:
                    line.append(len(ope)) # num_mas_of_o
                    for m_data in ope:
                        # Core: Generate new random actual values on each call to get_fuzzy_actual
                        f_actual = self.get_fuzzy_actual(m_data['low'], m_data['mid'], m_data['high'])
                        
                        line.extend([
                            m_data['mac'], 
                            m_data['low'], 
                            m_data['mid'], 
                            m_data['high'], 
                            f_actual
                        ])
                final_CASE.append(line)

            # Save File
            file_name = f"{self.feat.num_jobs}_{self.feat.num_mas}_{set_id}_{r_id:03d}.txt"
            with open(os.path.join(case_path, file_name), 'w') as f:
                for sublist in final_CASE:
                    f.write(' '.join(map(str, sublist)) + '\n')
        
        print(f"Successfully generated {num_realizations} realizations for Template {set_id}")


if __name__ == '__main__':
    gen = StabilityGenerator(num_jobs=10, num_mas=5)
    
    # Generate 5 sets of different blurred backgrounds, with 50 randomly sampled instances in each set
    for i in range(5):
        gen.generate_stability_set(set_id=i, num_realizations=50, gen_path="./data/stability_test")












