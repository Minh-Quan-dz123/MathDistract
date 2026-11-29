# File này định nghĩa cấu trúc dữ liệu chính của hệ thống.
# Định nghĩa class Q, class S và class A.

"""
class Q: 
 - thuộc tính: có ít nhất các thuộc tính sau
    + cần chứa nội dung câu hỏi, lời giải mẫu S0, đáp án mẫu A0
    + list[S]
    + nhãn Q 

 - phương thức: 
    + hàm gán nhãn gán nhãn chủ đề và loại câu hỏi: 
        input: nội dung của Q
        thực hiện: [trình bày ở file label_content.py] (của người 3)
        output: nhãn của Q 

    + hàm dùng để call api để yêu cầu LLM trả về danh sách các lời giải/phương pháp giải
      khác nhau cho bài này.
        input: nội dung của Q, S0, A0
        thực hiện: [call api, tự thiết kế chương trình, prompt]
        output: cũng tự thiết kế (có thể trả về danh sách lời giải thôi, ko cần phức tạp gì)
 - 
"""

"""
class S: đại diện cho từng bước giải (ví dụ S[1,2])
 - thuộc tính: có ít nhất các thuộc tính sau
    + cần chứa nội dung câu hỏi 
    + lời giải đúng của luồng hiện tại
    + đáp án đúng A0, đáp án sai A_i (A_i có thể đang rỗng)
    + nội dung bước tính toán hiện tại
    + loại nhãn sai của S (có 2 loại S, S tính đúng và S tính sai)
    + mô tả lỗi

 - phương thức: 
    + hàm gán nhãn gán nhãn lỗi sai (nếu S đang thuộc loại tính S)
        input: nội dung bước tính toán sai hiện tại
        thực hiện: [trình bày ở file label_content.py] (của người số 3)
        output: nhãn loại lỗi


    + hàm dùng để call api để tiêm lỗi (thường S loại tính đúng mới gọi)
        input: nội dung của Q, lời giải đúng của luồng hiện tại, A0, nội dung bước tính toán hiện tại
        thực hiện: [call api, tự thiết kế] 
        output: cũng tự thiết kế (có thể trả về danh sách các bước lời giải, trong đó bước đầu tiên là bước tiêm lỗi, còn các bước còn lại thì vẫn bình thường)
 
"""


"""
class A: đại diện cho từng từng đáp án (cả đáp án đúng và sai)
 - thuộc tính:
    + nội dung của A:
    + nhãn lỗi của A (nếu đây là đáp án sai)
    + điểm loại 1 (khởi tạo = 0)
    + điểm loại 2 (khởi tạo = 0)

 - phương thức: 
    + hàm chấm điểm: 
        input: nhãn lỗi của A
        thực hiện: truy vấn 2 file thống kê tỉ lệ lỗi là 
                general_error_probabilities.csv và topic_error_probabilities.csv
        output: [điểm loại 1, điểm loại 2]
 
"""

"""
Hàm xếp hạng các lỗi
def rank_distractors() -> đơn giản là 1 hàm sort các điểm loại 1, điểm loại 2 của danh sách các A
"""

"""
Lưu ý quan trọng, người thực hiện tự tìm cách để tối ưu việc LLM sinh quá nhiều phương pháp giải 
mà nó tự cho là khác nhau nhưng thật ra lại giống nhau, ví dụ tự gộp các bước để tự bịa ra 1 lời giải mới
"""


