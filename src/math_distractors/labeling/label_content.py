# File định nghĩa các hàm gán nhãn
"""
hàm gán nhãn gán nhãn chủ đề và loại bài tập
input: nội dung câu hỏi
thực hiện: 
    - call api hoặc chạy model ở local để thực hiện embedding nội dung đó sang dạng embedding vector ngữ nghĩa
    - tiến hành tính độ tương đồng cosin với các embedding vector trong embeddings/
    - lấy kết quả có cosin lớn nhất nhưng có thể cần phải kiểm soát những, ví dụ giá trị lớn nhất là 0.01 tức là nó cũng là lớn nhất đấy nhưng lại quá nhỏ
output: nhãn tương ứng

"""

"""
hàm gán nhãn gán nhãn loại lỗi
input: nội dung bước tính toán lỗi, mô tả lỗi
thực hiện: tự thiết kế: có thể lưu embedding riêng của các ví dụ lỗi và mô tả lỗi ở luồng offline
        sau đó dùng cách công thức để xếp hạng các ứng viên của 2 nhóm rồi dùng công thức chấm điểm 
        nào đó để tính điểm và chọn ra
output: nhãn loại lỗi
"""