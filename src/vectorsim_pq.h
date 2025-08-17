#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>


#define VECTOR_SIZE 256

struct elem {
	int32_t score;
	int32_t pos;
	void* ptr;
};


struct llm_symbol {
    using index = int;
    index prev;
    index next;
    const char * text;
    size_t n;
};

struct llm_bigram_spm {
    llm_symbol::index left;
    llm_symbol::index right;
    float score;
    size_t size;
};


class my_pq {
private:
    //variables
	int64_t* priority_arr;
	void** ptr_arr;
	int maxSize = 10000;
	int64_t vl = 4;
	int total_load;
	int load_hit;
	//int mask_load;
	int mask0;
	int maskF;
	int mask0F;
	int scalar_load;

    //functions
	void vector_init();
	void print_elem();
	bool priority_cmp(int64_t, int64_t);

public:
	int last_idx = 0;
	int token_len;

    //functions
	my_pq();
	my_pq(int maxSize);
    bool empty();
	int64_t size();
	void push(struct llm_bigram_spm input);
	struct llm_bigram_spm top();
	void pop();
	struct elem get_elem(int n);
	void print_result();
};