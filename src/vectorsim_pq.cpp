#include "vectorsim_pq.h"
#include <limits.h>

void my_pq::print_elem() {
    printf("---------print elements---------\n");
    for(int i = 1; i <= size(); i++) {
        printf("[%d]- score: %f pos: %d\n", i, ((struct llm_bigram_spm*)ptr_arr[i])->score, ((struct llm_bigram_spm*)ptr_arr[i])->left);
    }
    printf("--------------------------------\n\n");
}

my_pq::my_pq() {
    priority_arr = (int64_t*)malloc(sizeof(int64_t) * (maxSize + 1));
    ptr_arr = (void**) malloc(sizeof(struct llm_bigram_spm*) * (maxSize + 1));
    priority_arr[0] = 0;
    vl = 4;
    load_hit = 0;
    total_load = 0;
    //mask_load = 0;
    mask0 = 0;
    maskF = 0;
    mask0F = 0;
    last_idx = 0;
    scalar_load = 0;
}


my_pq::my_pq(int maxSize) : maxSize(maxSize) {
    priority_arr = (int64_t*)malloc(sizeof(int64_t) * (maxSize + 1));
    ptr_arr = (void**) malloc(sizeof(struct llm_bigram_spm*) * (maxSize + 1));
    priority_arr[0] = 0;
    vl = 4;
    load_hit = 0;
    total_load = 0;
    //mask_load = 0;
    mask0 = 0;
    maskF = 0;
    mask0F = 0;
    last_idx = 0;
    scalar_load = 0;
}

bool my_pq::empty() {
    return priority_arr[0] == 0LL;
}

int64_t my_pq::size() {
    return priority_arr[0];
}

bool my_pq::priority_cmp(int64_t a, int64_t b) {
    int32_t a_score = a >> 32;
    int32_t b_score = b >> 32;
    int32_t a_pos = a & 0xffffffff;
    int32_t b_pos = b & 0xffffffff;

    if((a_score > b_score) || (a_score == b_score && a_pos < b_pos)) return true;
    else return false;
}


void my_pq::push(struct llm_bigram_spm input) {
    int32_t score = input.score;
    int32_t pos = input.left;
    if(size() == maxSize) return;
    priority_arr[0]++;
    int64_t new_priority = (((int64_t)score) << 32) + pos;

    //new node generation
    struct llm_bigram_spm* new_ptr = (struct llm_bigram_spm*)malloc(sizeof(struct llm_bigram_spm));
    new_ptr->left = input.left;
    new_ptr->right = input.right;
    new_ptr->score = input.score;
    new_ptr->size = input.size;
    
    int32_t idx = size();
    int32_t mask;

    int load_cnt = 0;
    int required_load = 0;

/*
    if(idx == 1) {
        priority_arr[1] = new_priority;
        ptr_arr[1] = (void*)new_ptr;
        return;
    }
*/  
    printf("new node: [%d] | \t", score);
    int i = 1;
    while((idx >> i) > 0) {
        printf("[%d]\t", (int)((struct llm_bigram_spm*)ptr_arr[idx >> i])->score);
        i++;
    }
    printf("\n");

    while(idx > 0) {
        if(idx == 1) {
            priority_arr[1] = new_priority;
            ptr_arr[1] = (void*)new_ptr;
            break;
        }
        
        /*
        if(idx == size() && priority_cmp(priority_arr[idx / 2], new_priority)) {
            priority_arr[idx] = new_priority;
            ptr_arr[idx] = (void*)new_ptr;
            scalar_load++;
            break;
        }
        else {
        */
            mask = 0;
            //vector shift load
            //set mask priority.
            int tmp_load = 0;
            for(int i = 0; i < vl; i++) {
                int64_t tmp_priority;
                if((idx >> (i + 1)) > 0) {
                    tmp_priority = priority_arr[idx >> (i + 1)];
                    load_cnt++;
                    tmp_load++;
                }
                else {
                    tmp_priority = 0x7fffffffLL << 32;
                }
                if(priority_cmp(new_priority, tmp_priority)) mask |= (1 << i);
            }


            // printf("mask: %#x\n", mask);
            if(mask == 0) { //if new node is smallest priority
                priority_arr[idx] = new_priority;
                ptr_arr[idx] = (void*)new_ptr;
                required_load += 1;
                mask0 += tmp_load - 1;
                
                if(idx == size()) last_idx++;
                break;
            }
            else if(mask == ((1 << vl) - 1)) { //if new node is highest priority
                for(int i = 0; i < vl; i++) {
                    priority_arr[idx >> i] = priority_arr[idx >> (i + 1)];
                    ptr_arr[idx >> i] = ptr_arr[idx >> (i + 1)];
                }
                idx >>= vl;
                required_load += tmp_load;
            }
            else { // 0 <= pos < vl
                int tmp_required = 1;
                for(int i = 0; i < vl; i++) {
                    if(mask & (1 << i)) {
                        priority_arr[idx >> i] = priority_arr[idx >> (i + 1)];
                        ptr_arr[idx >> i] = ptr_arr[idx >> (i + 1)];
                        tmp_required++;
                    }
                    else {
                        priority_arr[idx >> i] = new_priority;
                        ptr_arr[idx >> i] = (void*)new_ptr;
                        break;
                    }
                }
                if(tmp_load > tmp_required) {
                    required_load += tmp_required;
                    mask0F += tmp_load - tmp_required;
                }
                else {
                    required_load += tmp_load;
                }

                break;
            }
            
       //}
    }

    total_load += load_cnt;
    load_hit += required_load;
    // if(load_cnt > required_load)
    //     load_hit += required_load;
    // else
    //     load_hit += load_cnt;
    // print_elem();
}

/*
void my_pq::push(struct llm_bigram_spm input) {
    int32_t score = input.score;
    int32_t pos = input.left;
    if(size() == maxSize) return;
    priority_arr[0]++;
    int64_t new_priority = (((int64_t)score) << 32) + pos;

    //new node generation
    struct llm_bigram_spm* new_ptr = (struct llm_bigram_spm*)malloc(sizeof(struct llm_bigram_spm));
    new_ptr->left = input.left;
    new_ptr->right = input.right;
    new_ptr->score = input.score;
    new_ptr->size = input.size;
    
    int32_t idx = size();
    int32_t mask;

    int load_cnt = 0;
    int required_load = 0;

    while(idx > 0) {
        if(idx == 1) {
            priority_arr[1] = new_priority;
            ptr_arr[1] = (void*)new_ptr;
            break;
        }
        
        if(idx == size() && priority_cmp(priority_arr[idx / 2], new_priority)) {
            priority_arr[idx] = new_priority;
            ptr_arr[idx] = (void*)new_ptr;
            break;
        }
        else {
        
            mask = 0;
            //vector shift load
            //set mask priority.
            int tmp_load = 0;
            for(int i = 0; i < vl; i++) {
                int64_t tmp_priority;
                if((idx >> (i + 1)) > 0) {
                    tmp_priority = priority_arr[idx >> (i + 1)];
                    load_cnt++;
                    tmp_load++;
                }
                else {
                    tmp_priority = 0x7fffffffLL << 32;
                }
                if(priority_cmp(new_priority, tmp_priority)) mask |= (1 << i);
            }


            // printf("mask: %#x\n", mask);
            if(mask == 0) { //if new node is smallest priority
                priority_arr[idx] = new_priority;
                ptr_arr[idx] = (void*)new_ptr;
                required_load += 1;
                mask0 += tmp_load - 1;
                
                if(idx == size()) last_idx++;
                break;
            }
            else if(mask == ((1 << vl) - 1)) { //if new node is highest priority
                for(int i = 0; i < vl; i++) {
                    priority_arr[idx >> i] = priority_arr[idx >> (i + 1)];
                    ptr_arr[idx >> i] = ptr_arr[idx >> (i + 1)];
                }
                idx >>= vl;
                required_load += tmp_load;
            }
            else { // 0 <= pos < vl
                int tmp_required = 1;
                for(int i = 0; i < vl; i++) {
                    if(mask & (1 << i)) {
                        priority_arr[idx >> i] = priority_arr[idx >> (i + 1)];
                        ptr_arr[idx >> i] = ptr_arr[idx >> (i + 1)];
                        tmp_required++;
                    }
                    else {
                        priority_arr[idx >> i] = new_priority;
                        ptr_arr[idx >> i] = (void*)new_ptr;
                        break;
                    }
                }
                if(tmp_load > tmp_required) {
                    required_load += tmp_required;
                    mask0F += tmp_load - tmp_required;
                }
                else {
                    required_load += tmp_load;
                }

                break;
            }
            
       }
    }

    total_load += load_cnt;
    load_hit += required_load;
    // if(load_cnt > required_load)
    //     load_hit += required_load;
    // else
    //     load_hit += load_cnt;
    // print_elem();
}
*/


struct llm_bigram_spm my_pq::top() {
    return *(struct llm_bigram_spm*)ptr_arr[1];
}

void my_pq::pop() {
    if(size()  == 0) return;
    priority_arr[0]--;
    int32_t cnt = size();
    /*
    printf("ptr_arr[1]->score: %#lf\n", ((struct llm_bigram_spm*)ptr_arr[1])->score);
    printf("ptr_arr[1]->pos: %d\n", ((struct llm_bigram_spm*)ptr_arr[1])->left);
    printf("sizeof(struct llm_bigram_spm): %ld\n", sizeof(struct llm_bigram_spm));
    printf("sizeof(struct llm_symbol): %ld\n", sizeof(struct llm_symbol));
    printf("sizeof(size_t): %ld\n", sizeof(size_t));
    printf("before free\n");
    */
    if(ptr_arr[1] != nullptr) {
        free(ptr_arr[1]);
        ptr_arr[1] = nullptr;
    }

    priority_arr[1] = priority_arr[cnt+1];
    ptr_arr[1] = ptr_arr[cnt+1];

    int cur = 1;
    while(cur * 2 <= cnt) {
        int child = cur * 2;

        if(child < cnt) {
            struct elem left_elem = get_elem(child);
            struct elem right_elem = get_elem(child + 1);

            if(left_elem.score < right_elem.score || (left_elem.score == right_elem.score && left_elem.pos > right_elem.pos)) child++;
        }

        struct elem parent_elem = get_elem(cur);
        struct elem child_elem = get_elem(child);

        if(parent_elem.score < child_elem.score || (parent_elem.score == child_elem.score && parent_elem.pos > child_elem.pos)) {
            int64_t tmp1 = priority_arr[cur];
            priority_arr[cur] = priority_arr[child];
            priority_arr[child] = tmp1;

            struct llm_bigram_spm* tmp2 = (struct llm_bigram_spm*)ptr_arr[cur];
            ptr_arr[cur] = ptr_arr[child];
            ptr_arr[child] = (void*)tmp2;

            cur = child;
        }
        else {
            break;
        }
    }
    //free(free_ptr);

    // print_elem();
}

struct elem my_pq::get_elem(int n) {
    struct elem ret;

    ret.score = priority_arr[n] >> 32;
    ret.pos = priority_arr[n] & 0xffff;
    ret.ptr = ptr_arr[n];

    return ret;
}

void my_pq::print_result() {

    std::ofstream wikifile("wiki_result.txt", std::ios::app);

    if(!wikifile.is_open()) {
        std::cerr << "파일 열 수 없음\n" << std::endl;
        return;
    }

    /*
    printf("-----------------------------\n");
    printf("mask < 0: %d\n", mask0);
    printf("0 <= mask < vl: %d\n", mask0F);
    printf("vl < mask: %d\n", maskF);
    //printf("mask load: %d\n", mask_load);
    //printf("last_idx: %d\n", last_idx);
    printf("total load: %d\n", total_load);
    printf("load hit count: %d\n", load_hit);
    printf("load miss count: %d\n", total_load - load_hit);
    printf("load hit ratio: %f\n", (float)load_hit / total_load);
    printf("scalar load: %d\n", scalar_load);
    printf("-----------------------------\n");
    */
    
    wikifile << token_len << ' ';
    wikifile << total_load << ' ';
    wikifile << load_hit << ' ';
    wikifile << total_load - load_hit << ' ';
    wikifile << (float)(total_load - load_hit) / total_load << '\n';
    


}