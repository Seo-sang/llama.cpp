def save_to_file(content, file_cnt):
    file_name = f"./wikitext-103/tests/output_{file_cnt}.txt"
    with open(file_name, 'w') as outFile:
        outFile.write(content)

def load_file(input_file):

    file_cnt = 0

    with open(input_file, 'r') as inFile:
        buffer = []

        for line in inFile:
            if line[1] == '=' and line[-3] == '=':
                if buffer:
                    save_to_file(''.join(buffer), file_cnt)
                    buffer = []
                    buffer.append(line)
                    file_cnt += 1
            else:
                if len(line) > 2:
                    buffer.append(line)
        
        if buffer:
            save_to_file(''.join(buffer), file_cnt)

load_file('./wikitext-103/wiki.test.tokens')