"""
Stage 3.1 - Build standardized evaluation dataset (120 questions) and completely
disjoint fine-tuning training pairs (240 pairs) from data/processed/.

Outputs:
  - data/eval/test_set.json (120 items: 75 tra_cuu_quy_dinh, 33 tim_bieu_mau, 12 ngoai_pham_vi)
  - data/eval/train_pairs.json (240 disjoint Q&A-passage pairs for embedding fine-tuning)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"
BM_PATH = REPO_ROOT / "data" / "processed" / "bieu_mau_index.jsonl"
EVAL_DIR = REPO_ROOT / "data" / "eval"


def load_chunks() -> dict[str, dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {r["chunk_id"]: r for r in rows}


def load_bieu_mau() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in BM_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# 75 grounded regulation / policy Q&A specs: (chunk_id, cau_hoi, dap_an_tham_khao)
REG_SPECS: list[tuple[str, str, str]] = [
    # --- HOC PHI (20) ---
    ("DOC-49_C289", "Chính sách học phí và miễn giảm học phí hiện nay của trường căn cứ theo nghị định nào của Chính phủ?",
     "Căn cứ theo Nghị định số 238/2025/NĐ-CP ngày 03/9/2025 của Thủ tướng Chính phủ quy định về chính sách học phí, miễn, giảm, hỗ trợ học phí và hỗ trợ chi phí học tập."),
    ("DOC-49_C298", "Cơ quan nào quản lý nhà nước và ban hành định mức kinh tế - kỹ thuật về học phí giáo dục đại học?",
     "Bộ, cơ quan ngang bộ trong phạm vi nhiệm vụ, quyền hạn thực hiện quản lý nhà nước về học phí, ban hành định mức kinh tế - kỹ thuật hoặc phối hợp với Bộ Giáo dục và Đào tạo."),
    ("DOC-49_C306", "Mức trần học phí đối với cơ sở giáo dục đại học công lập chưa tự bảo đảm chi thường xuyên từ năm học 2025-2026 được quy định tại đâu?",
     "Được quy định theo bảng mức trần học phí (nghìn đồng/người học/tháng) cho năm học 2025-2026 và 2026-2027 trong Nghị định 238/2025/NĐ-CP trích tại Sổ tay sinh viên 2026."),
    ("DOC-49_C316", "Nhà trường căn cứ vào đâu để quyết định mức thu học phí cụ thể cho từng ngành và chương trình đào tạo?",
     "Cơ sở giáo dục công lập căn cứ vào mức trần học phí và định mức kinh tế - kỹ thuật hoặc định mức chi phí của từng ngành, chương trình đào tạo để quyết định mức thu cụ thể."),
    ("DOC-49_C323", "Học phí thu được tại trường phải nộp và quản lý qua đâu?",
     "Cơ sở giáo dục có trách nhiệm tổ chức thu học phí và nộp vào ngân hàng thương mại hoặc Kho bạc Nhà nước để quản lý, sử dụng; nếu thu tiền mặt phải định kỳ chuyển toàn bộ vào tài khoản."),
    ("DOC-49_C333", "Sinh viên dân tộc thiểu số thuộc hộ nghèo hoặc hộ cận nghèo có được miễn học phí không?",
     "Có. Sinh viên học tại cơ sở giáo dục đại học là người dân tộc thiểu số có cha hoặc mẹ hoặc cả cha và mẹ hoặc ông, bà (nếu ở với ông, bà) thuộc hộ nghèo hoặc hộ cận nghèo thuộc diện được miễn học phí."),
    ("DOC-49_C346", "Đối tượng học sinh vùng đặc biệt khó khăn theo quy định miễn giảm học phí cần điều kiện gì về nơi thường trú?",
     "Bản thân và cha hoặc mẹ hoặc người giám hộ (nếu ở với người giám hộ) phải có nơi thường trú và đang học tại cơ sở giáo dục ở vùng đặc biệt khó khăn theo quy định."),
    ("DOC-49_C359", "Ngân sách nhà nước cấp bù tiền miễn, giảm học phí cho sinh viên học tại cơ sở giáo dục công lập như thế nào?",
     "Ngân sách nhà nước có trách nhiệm cấp bù tiền miễn, giảm học phí đối với người học tại cơ sở giáo dục công lập theo quy định của Nghị định 238/2025/NĐ-CP."),
    ("DOC-49_C368", "Thời gian tối đa cấp bù miễn, giảm học phí và hỗ trợ chi phí học tập mỗi năm học là bao nhiêu tháng?",
     "Kinh phí cấp bù được cấp theo thời gian học thực tế, tối đa không quá 9 tháng/năm học đối với bậc phổ thông/mầm non và theo quy định thực tế đối với giáo dục đại học."),
    ("DOC-49_C375", "Trường đại học chi trả tiền hỗ trợ chi phí học tập cho sinh viên từ nguồn nào?",
     "Từ kinh phí hỗ trợ chi phí học tập được Kho bạc Nhà nước chuyển vào tài khoản của cơ sở giáo dục, sau đó trường chi trả cho đúng đối tượng và quyết toán theo quy định."),
    ("DOC-49_C388", "Số liệu quyết toán kinh phí cấp bù miễn, giảm học phí được tổng hợp vào đâu?",
     "Được tổng hợp chung trong báo cáo quyết toán chi ngân sách nhà nước hằng năm của đơn vị theo đúng quy định của Luật Ngân sách nhà nước."),
    ("DOC-49_C396", "Việc điều chỉnh mức học phí hằng năm của cơ sở giáo dục đại học công lập dựa trên những căn cứ nào?",
     "Căn cứ chính sách phát triển kinh tế - xã hội, chỉ số lạm phát và tốc độ tăng trưởng kinh tế hằng năm để quyết định điều chỉnh mức học phí theo quy định."),
    ("DOC-76_C005", "Sinh viên là con của người có công với cách mạng cần nộp những giấy tờ gì để xin miễn, giảm học phí năm học 2025-2026?",
     "Hồ sơ gồm: 1. Đơn xin đề nghị MGHP (theo mẫu); 2. Bản sao giấy khai sinh; 3. Giấy xác nhận của cơ quan quản lý đối tượng người có công (bản sao giấy chứng nhận liệt sĩ, thẻ thương/bệnh binh hoặc quyết định hưởng trợ cấp chất độc hóa học)."),
    ("DOC-76_C011", "Sinh viên người dân tộc thiểu số ở thôn/bản đặc biệt khó khăn (không thuộc nhóm dân tộc rất ít người) có cần nộp lại giấy xác nhận hàng kỳ không?",
     "Có. Dù được xét hưởng cả khóa học tính từ thời điểm nộp hồ sơ, giấy xác nhận vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn phải nộp lại vào đầu mỗi kỳ học."),
    ("DOC-76_C015", "Mức hỗ trợ chi phí học tập cho sinh viên dân tộc thiểu số thuộc hộ nghèo/cận nghèo năm học 2025-2026 là bao nhiêu?",
     "Mức hỗ trợ chi phí học tập bằng 60% mức lương cơ sở, hưởng 10 tháng/năm học theo thời gian đào tạo chính thức."),
    ("DOC-76_C017", "Sinh viên người dân tộc ít người ở vùng cao, vùng sâu có hộ khẩu thường trú ít nhất bao nhiêu năm để hưởng trợ cấp xã hội?",
     "Phải có hộ khẩu thường trú ít nhất từ 3 năm trở lên (tính đến thời điểm vào học tại trường) kèm giấy xác nhận nơi cư trú của cơ quan công an."),
    ("DOC-76_C020", "Sinh viên có hoàn cảnh đặc biệt khó khăn về kinh tế, vượt khó học tập cần điều kiện học lực và rèn luyện thế nào để xét trợ cấp xã hội?",
     "Thuộc hộ nghèo có giấy xác nhận của UBND cấp xã và có điểm học lực, điểm rèn luyện đạt loại Giỏi trở lên (xét theo từng học kỳ)."),
    ("DOC-01_C001", "Quyết định sửa đổi, bổ sung mức thu học phí chương trình đào tạo chất lượng cao năm học 2025-2026 mới nhất ban hành khi nào?",
     "Được ban hành theo Quyết định số 1447/QĐ-ĐHCNTT&TT (sửa đổi lần 2 mức thu học phí chương trình chất lượng cao năm học 2025-2026)."),
    ("DOC-02_C005", "Quy định mức thu học phí cho hình thức đào tạo Chính quy và Vừa làm vừa học năm học 2025-2026 được ban hành kèm văn bản nào?",
     "Ban hành kèm Quyết định số 927/QĐ-ĐHCNTT&TT ngày 15/7/2025 áp dụng cho hình thức đào tạo Chính quy và Vừa làm vừa học năm học 2025-2026."),
    ("DOC-03_C004", "Quy định mức thu học phí đào tạo từ xa năm học 2025-2026 có hiệu lực từ thời điểm nào?",
     "Quyết định mức thu học phí đào tạo từ xa năm học 2025-2026 có hiệu lực thi hành kể từ học kỳ 1 năm học 2025-2026."),

    # --- HOC BONG (15) ---
    ("DOC-49_C415", "Quy định về học bổng số 488/QĐ-ĐHCNTT&TT áp dụng cho đối tượng sinh viên nào?",
     "Cụ thể hóa về đối tượng, tiêu chuẩn, nguyên tắc xét cấp học bổng đối với sinh viên đại học hệ chính quy của Trường Đại học Công nghệ Thông tin và Truyền thông."),
    ("DOC-49_C416", "Học bổng khuyến khích (HBKK) của Trường ĐH CNTT&TT gồm những hình thức nào?",
     "HBKK của Trường ĐH CNTT&TT được xét trên hai hình thức chính là Học bổng khuyến khích học tập (HB KKHT) và Học bổng khuyến khích tân sinh viên (HB KKTSV)."),
    ("DOC-49_C417", "Học bổng tài trợ dành cho sinh viên ICTU được triển khai trên cơ sở nào?",
     "Là học bổng của các tổ chức, cá nhân trong và ngoài nước dành cho sinh viên thông qua các thỏa thuận hợp tác với Trường hoặc qua Công văn/Thông báo tài trợ học bổng."),
    ("DOC-49_C419", "Hội đồng xét học bổng của trường gồm những thành phần nào?",
     "Chủ tịch Hội đồng là Hiệu trưởng hoặc Phó hiệu trưởng được ủy quyền; Thường trực Hội đồng là Trưởng phòng Công tác người học; Ủy viên gồm đại diện lãnh đạo Phòng Đào tạo và các đơn vị liên quan."),
    ("DOC-49_C427", "Nếu hai sinh viên có điểm trung bình chung hệ số 4 bằng nhau khi xét HB KKHT thì xét tiêu chí phụ nào trước?",
     "Ưu tiên lần lượt: a) Sinh viên có điểm trung bình chung theo thang điểm 10 cao hơn; b) Sinh viên có điểm rèn luyện của học kỳ xét học bổng cao hơn."),
    ("DOC-49_C428", "Điều kiện xét học bổng khuyến khích học tập ở học kỳ cuối cùng của khóa học có thêm yêu cầu gì?",
     "Ngoài tiêu chuẩn chung, sinh viên phải đạt điểm trung bình chung toàn khóa lần thứ nhất từ 3,2 trở lên (thang điểm hệ số 4)."),
    ("DOC-49_C430", "Theo QĐ 488/2026, mức học bổng KKHT loại Xuất sắc được tính chênh lệch bao nhiêu so với loại Giỏi?",
     "Mức HB KKHT loại Xuất sắc = Mức HB KKHT loại Giỏi + 100.000đ."),
    ("DOC-49_C436", "Sinh viên được nhận tiền học bổng khuyến khích học tập qua hình thức nào?",
     "Phòng Kế hoạch Đầu tư và Tài chính căn cứ Quyết định cấp HB KKHT thực hiện chi trả bằng cách chuyển trực tiếp vào tài khoản cá nhân của sinh viên."),
    ("DOC-49_C437", "Đơn vị nào có trách nhiệm xét điểm rèn luyện, xét kỷ luật và tạm tính học bổng khuyến khích học tập cho sinh viên?",
     "Các Khoa/Viện và Phòng Công tác người học thực hiện xét điểm rèn luyện, xét kỷ luật; Phòng Kế hoạch Đầu tư và Tài chính phân bổ kinh phí; Phòng CTNH tạm tính và tổng hợp danh sách xét học bổng."),
    ("DOC-49_C440", "Sinh viên nhận Học bổng khuyến khích tân sinh viên (HB KKTSV) có được tiếp tục nhận ở các năm học sau không?",
     "Có thể tiếp tục được cấp trong các năm học tiếp theo nếu sinh viên đạt đủ điều kiện duy trì học bổng theo quy định."),
    ("DOC-49_C447", "Học bổng khuyến khích tân sinh viên được ban hành quyết định cấp lần đầu vào thời điểm nào?",
     "Nhà trường ban hành Quyết định cấp HB KKTSV vào học kỳ 1 của năm học đầu tiên; các kỳ tiếp theo Phòng CTNH xét theo điều kiện duy trì tại Điều 17."),
    ("DOC-75_C006", "Sinh viên cần đăng ký tối thiểu bao nhiêu tín chỉ mỗi học kỳ để đủ điều kiện xét học bổng KKHT?",
     "Phải đăng ký học tối thiểu 15 tín chỉ (hoặc bằng số tín chỉ tối đa mở cho ngành đó ở mỗi học kỳ), không có học phần nào điểm F (trừ Giáo dục thể chất) và điểm TB các học phần thi lần 1 đạt loại Khá trở lên."),
    ("DOC-75_C010", "Theo QĐ 239/2022 trong CV 423/2022, mức học bổng KKHT hệ đại học chính quy 4 năm là bao nhiêu một tháng?",
     "Hệ ĐHCQ 4 năm: Xuất sắc 1.180.000đ/tháng, Giỏi 1.080.000đ/tháng, Khá 980.000đ/tháng; học bổng được cấp 5 tháng/kỳ."),
    ("DOC-38_C001", "Quyết định số 1681/QĐ-ĐHCNTT&TT ngày 03/11/2025 liên quan đến việc cấp học bổng cho đối tượng nào?",
     "Cấp học bổng khuyến khích học tập cho sinh viên lớp CNTT K22A QT Đợt học 3, học kỳ 2 năm học 2024-2025."),
    ("DOC-38_C004", "Trong Quyết định 1681/QĐ-ĐHCNTT&TT, tổng số tiền học bổng thực chi sau khi thu hồi là bao nhiêu?",
     "Tổng cấp là 14.499.000đ, thu hồi học bổng HK1 năm học 2024-2025 là 7.912.000đ, số tiền cần phải chi là 6.587.000đ."),

    # --- QUY CHE DAO TAO & CONG TAC HSSV (40) ---
    ("DOC-49_C586", "Quy định về đào tạo trình độ đại học theo hệ thống tín chỉ mới nhất của ICTU ban hành theo quyết định nào?",
     "Ban hành kèm theo Quyết định số 515/QĐ-ĐHCNTT&TT ngày 15 tháng 4 năm 2025 của Hiệu trưởng Trường Đại học Công nghệ Thông tin và Truyền thông."),
    ("DOC-49_C595", "Thời gian đào tạo thiết kế chuẩn của một khóa học trình độ đại học tại trường kéo dài bao lâu?",
     "Khóa học trình độ đại học được thiết kế từ 4 đến 5 năm học tùy theo ngành đào tạo và đối tượng đào tạo."),
    ("DOC-49_C603", "Hoạt động giảng dạy của hệ đào tạo vừa làm vừa học được tổ chức ở đâu?",
     "Thực hiện tại trường hoặc tại cơ sở phối hợp đào tạo; riêng thực hành, thực tập, trải nghiệm thực tế và giảng dạy trực tuyến có thể thực hiện ngoài trường hoặc cơ sở phối hợp."),
    ("DOC-49_C609", "Khi nhập học đầu khóa, sinh viên được nhà trường cung cấp những thông tin gì?",
     "Được cung cấp các văn bản pháp quy của Bộ GD&ĐT, quy định của ĐHTN và của trường về học tập, rèn luyện, cùng nội dung và mục tiêu chương trình đào tạo."),
    ("DOC-49_C615", "Sinh viên có học phần bị điểm không đạt phải xử lý như thế nào?",
     "Phải đăng ký học lại học phần đó theo quy định; điểm của lần học cuối cùng là điểm chính thức của học phần."),
    ("DOC-49_C624", "Sinh viên bị ốm trong quá trình học hoặc trong đợt thi cần làm gì?",
     "Sinh viên xin nghỉ ốm trong quá trình học hoặc đợt thi phải có đơn xin phép và giấy xác nhận y tế theo quy định."),
    ("DOC-49_C636", "Trong trường hợp nào sinh viên được xếp loại điểm I?",
     "Khi trong thời gian học hoặc thi kết thúc học kỳ, sinh viên bị ốm, tai nạn hoặc có lý do chính đáng không thể dự thi/kiểm tra và được trưởng đơn vị chuyên môn/phòng đào tạo cho phép."),
    ("DOC-49_C643", "Đề thi kết thúc học phần có thể tổ chức theo những hình thức nào?",
     "Có thể tổ chức dưới hình thức thi viết (trắc nghiệm hoặc tự luận), thi vấn đáp, làm bài tập lớn/tiểu luận, thực hành hoặc kết hợp các hình thức trên."),
    ("DOC-49_C649", "Việc đánh giá khóa luận tốt nghiệp đại học phải do ít nhất bao nhiêu giảng viên đảm nhiệm và chấm theo thang điểm nào?",
     "Phải do ít nhất hai giảng viên đảm nhiệm và được chấm theo thang điểm 10 trước khi quy đổi sang điểm chữ."),
    ("DOC-49_C657", "Điểm trung bình học kỳ, năm học và điểm trung bình tích lũy được làm tròn đến mấy chữ số thập phân?",
     "Được làm tròn đến 02 chữ số thập phân theo công thức tính bình quân gia quyền số tín chỉ của các học phần."),
    ("DOC-49_C668", "Sinh viên năm thứ nhất hoặc năm cuối khóa có được chuyển sang ngành đào tạo khác không?",
     "Không. Điều kiện chuyển ngành hoặc chuyển chương trình là sinh viên không đang ở trình độ năm thứ nhất hoặc năm cuối khóa."),
    ("DOC-49_C676", "Sinh viên của trường có thể học một số học phần tại đơn vị hợp tác đào tạo trong ĐHTN không?",
     "Có, trên cơ sở quy định công nhận lẫn nhau về quy trình, nội dung đào tạo và giá trị tín chỉ giữa Nhà trường và đơn vị hợp tác đào tạo trong ĐHTN."),
    ("DOC-49_C682", "Thời gian tối đa được phép học đối với sinh viên học cùng lúc hai chương trình là bao lâu?",
     "Là thời gian tối đa quy định cho chương trình thứ nhất; khi học chương trình thứ hai, sinh viên được công nhận kết quả các học phần tương đương."),
    ("DOC-49_C689", "Sinh viên bậc cử nhân có thể đăng ký học trước các học phần của chương trình kỹ sư từ học kỳ nào?",
     "Từ học kỳ 7, sinh viên đang học chương trình cử nhân có thể làm đơn đăng ký học trước các học phần thuộc chương trình đào tạo kỹ sư cùng ngành."),
    ("DOC-60_C019", "Đề án Mô hình một cửa Hỗ trợ sinh viên của trường được xây dựng dựa trên cơ sở pháp lý nào của Thủ tướng Chính phủ?",
     "Căn cứ Quyết định số 468/QĐ-TTg ngày 27/3/2021 của Thủ tướng Chính phủ phê duyệt đề án đổi mới thực hiện cơ chế một cửa, một cửa liên thông trong giải quyết thủ tục hành chính."),
    ("DOC-60_C033", "Bộ phận một cửa hỗ trợ sinh viên giải đáp những thắc mắc thủ tục hành chính phổ biến nào?",
     "Giải đáp các thủ tục như xin chuyển lớp, chuyển ngành, xin rút học phí nộp thừa, tư vấn đăng ký học và các thủ tục học vụ, rèn luyện khác."),
    ("DOC-60_C054", "Trong quy trình giải quyết thủ tục bảo lưu kết quả học tập, đơn vị nào soạn thảo quyết định trình Ban Giám hiệu ký?",
     "Phòng Công tác Học sinh - Sinh viên (CT HSSV) soạn thảo quyết định bảo lưu kết quả học tập trình Ban Giám hiệu ký và phối hợp bàn giao cho cán bộ một cửa."),
    ("DOC-60_C082", "Thủ tục đăng ký học muộn, học cải thiện hoặc hủy học phần đăng ký được thực hiện qua đâu?",
     "Sinh viên nộp đơn trực tiếp tại bộ phận một cửa để làm thủ tục đăng ký học bổ sung/học muộn/cải thiện hoặc hủy học phần khi hết hạn đăng ký trực tuyến."),
    ("DOC-64_C006", "Quyết định 580/QĐ-ĐHCNTT&TT ngày 06/9/2021 quy định về những nội dung gì?",
     "Quy định tổ chức và quản lý đào tạo trình độ đại học theo hệ thống tín chỉ, gồm chương trình đào tạo, tổ chức giảng dạy, đánh giá kết quả học tập và cấp bằng tốt nghiệp."),
    ("DOC-64_C043", "Yêu cầu chung về tổ chức giảng dạy và học tập trong quy chế đào tạo tín chỉ là gì?",
     "Phát huy năng lực chuyên môn và trách nhiệm nghề nghiệp của giảng viên, đồng thời phát huy vai trò chủ động và đề cao trách nhiệm học tập của sinh viên."),
    ("DOC-64_C070", "Đầu học kỳ cuối khóa, sinh viên đủ điều kiện có thể đăng ký thực hiện nội dung gì?",
     "Sinh viên đạt mức quy định của trường có thể đăng ký làm đồ án, khóa luận tốt nghiệp hoặc học thêm một số học phần chuyên môn thay thế."),
    ("DOC-64_C097", "Ai có thẩm quyền quy định cụ thể về điều kiện và thủ tục xét nghỉ học tạm thời, tiếp nhận trở lại học và cho thôi học?",
     "Hiệu trưởng quy định cụ thể về điều kiện, thẩm quyền, thủ tục xét nghỉ học tạm thời, tiếp nhận trở lại học, cho thôi học và bảo lưu kết quả đã tích lũy."),
    ("DOC-65_C001", "Quy trình quản lý điểm tại ICTU được ban hành theo văn bản nào?",
     "Ban hành theo Quyết định số 364/QĐ-ĐHCNTT&TT ngày 01/6/2021 của Hiệu trưởng Trường Đại học Công nghệ Thông tin và Truyền thông."),
    ("DOC-65_C020", "Theo Quy trình quản lý điểm, giảng viên phải chấm thi môn tự luận và nộp điểm trong thời hạn bao lâu?",
     "Giảng viên chấm thi môn tự luận trong vòng 7 ngày sau khi cắt phách và nhập/nộp kết quả điểm lên hệ thống IU ngay sau khi chấm xong."),
    ("DOC-68_C018", "Sinh viên chương trình chất lượng cao có chứng chỉ tiếng Anh quốc tế đạt chuẩn có được miễn thi kiểm tra năng lực tiếng Anh đầu vào không?",
     "Có. Sinh viên có chứng chỉ tiếng Anh quốc tế có điểm quy đổi tương đương đạt hoặc cao hơn điểm kiểm tra năng lực tiếng Anh đầu vào được xem xét miễn thi."),
    ("DOC-68_C083", "Sinh viên chương trình đào tạo chất lượng cao có được xét nhận học bổng tài năng và học bổng khác không?",
     "Có. Sinh viên CTCLC được xem xét nhận học bổng dành cho sinh viên tài năng từ Quỹ học bổng tài năng và các học bổng khác theo quy định."),
    ("DOC-69_C001", "Quyết định 520/QĐ-ĐHCNTT&TT ngày 14/9/2020 sửa đổi nội dung nào của Quy định đào tạo chất lượng cao QĐ 472/2019?",
     "Sửa đổi, bổ sung Điều 14 của Quy định đào tạo chất lượng cao trình độ đại học (QĐ 472/2019) về việc chuyển đổi giữa chương trình chất lượng cao và đại trà."),
    ("DOC-71_C001", "Quyết định 521/QĐ-ĐHCNTT&TT ngày 14/9/2020 quy định về vấn đề gì?",
     "Ban hành Quy định công nhận chuyển đổi kết quả học tập trong đào tạo liên thông, văn bằng 2 tại Trường Đại học Công nghệ Thông tin và Truyền thông."),
    ("DOC-73_C001", "Quy định về công tác kiến tập đối với sinh viên đại học hệ chính quy theo hệ thống tín chỉ là văn bản nào?",
     "Quyết định số 223/QĐ-ĐHCNTT&TT ngày 11/3/2019 ban hành Quy định kiến tập đối với đào tạo đại học hệ chính quy theo hệ thống tín chỉ."),
    ("DOC-74_C003", "Quy định công tác thực tập tốt nghiệp đối với đào tạo đại học hệ chính quy theo hệ thống tín chỉ ban hành theo quyết định nào?",
     "Ban hành theo Quyết định số 1175/QĐ-ĐHCNTT&TT ngày 30/10/2017 (thay thế QĐ 739/2016)."),
    ("DOC-74_C020", "Cơ sở tiếp nhận thực tập tốt nghiệp có trách nhiệm gì đối với sinh viên thực tập?",
     "Hỗ trợ vật tư, thiết bị, hướng dẫn an toàn lao động, quản lý sinh viên trong thời gian thực tập tại đơn vị và phối hợp đánh giá kết quả thực tập."),
    ("DOC-40_C004", "Quy định tổ chức và đánh giá hoạt động ngoại khóa cho sinh viên ĐHCQ được ban hành kèm theo quyết định nào?",
     "Ban hành kèm theo Quyết định số 113/QĐ-ĐHCNTT&TT ngày 29/01/2024 của Hiệu trưởng Trường Đại học Công nghệ Thông tin và Truyền thông."),
    ("DOC-40_C026", "Khi tham gia hoạt động ngoại khóa, sinh viên có thể được phân loại theo các vai trò nào để tính điểm?",
     "Được phân loại tùy theo tính chất đóng góp của sinh viên, bao gồm vai trò tham dự chương trình, ban tổ chức/hỗ trợ hoặc thành tích đạt được."),
    ("DOC-40_C047", "Điểm hoạt động ngoại khóa (HĐNK) trong mỗi kỳ học được quy đổi để làm gì?",
     "Điểm HĐNK trong mỗi kỳ học được quy đổi sang một phần trong điểm rèn luyện theo quy định của Trường và làm căn cứ đánh giá các nội dung liên quan tới sinh viên."),
    ("DOC-41_C029", "Thang điểm đánh giá kết quả rèn luyện sinh viên được xếp loại từ Xuất sắc đến Kém như thế nào?",
     "90–100 điểm: Xuất sắc; 80 đến dưới 90: Tốt; 65 đến dưới 80: Khá; 50 đến dưới 65: Trung bình; 35 đến dưới 50: Yếu; dưới 35: Kém."),
    ("DOC-41_C048", "Thành phần Hội đồng đánh giá kết quả rèn luyện sinh viên cấp khoa gồm những ai?",
     "Chủ tịch Hội đồng là Trưởng khoa hoặc Phó trưởng khoa được ủy quyền, cùng các thành viên theo quy định cấp khoa giúp Trưởng khoa xem xét, đánh giá kết quả rèn luyện."),
    ("DOC-43_C009", "Sinh viên không đeo thẻ sinh viên khi vào trường hoặc phòng thi sẽ bị xử lý thế nào?",
     "Nhà trường áp dụng đeo thẻ bắt buộc đối với toàn bộ sinh viên; sinh viên không đeo thẻ không được vào lớp học, phòng thực hành, thư viện, không được dự thi kiểm tra hoặc làm việc với các đơn vị."),
    ("DOC-63_C001", "Quy định quản lý và sử dụng hộp thư điện tử của người học mới nhất ban hành theo quyết định nào?",
     "Ban hành theo Quyết định số 1876/QĐ-ĐHCNTT&TT ngày 28/11/2025 về việc quản lý, sử dụng hộp thư điện tử của người học."),
    ("DOC-63_C019", "Các thông báo, lịch học, lịch thi gửi qua email sinh viên do trường cấp có giá trị như thế nào?",
     "Mọi thông tin, văn bản, lịch học, lịch thi do Nhà trường, các Khoa hoặc đơn vị gửi tới email người học được coi là thông tin chính thức; người học có nghĩa vụ kiểm tra và thực hiện."),
    ("DOC-77_C001", "Kế hoạch xét tốt nghiệp năm 2026 cho sinh viên hệ đại học chính quy dự kiến có mấy đợt và bắt đầu từ khi nào?",
     "Dự kiến có 5 đợt xét tốt nghiệp trong năm 2026: Đợt 1 (01/12/2025–31/01/2026), Đợt 2 (01/4–31/5/2026), Đợt 3 (01/6–31/7/2026), Đợt 4 (01/8–30/9/2026), Đợt 5 (01/10–30/11/2026)."),
]

# Natural student queries for all 33 forms (BM-01..BM-33)
BM_QUERIES: dict[str, str] = {
    "BM-01": "Em lỡ hết hạn đăng ký tín chỉ online muốn xin đăng ký học bổ sung thì dùng mẫu đơn nào và tải ở đâu?",
    "BM-02": "Cho em xin link tải đơn xin hủy học phần đã đăng ký khi đã đóng cổng đăng ký trực tuyến.",
    "BM-03": "Em hết thời gian bị đình chỉ học tập muốn làm đơn xin quay trở lại học tiếp thì tải biểu mẫu nào?",
    "BM-04": "Sau khi hết thời gian nghỉ học tạm thời và bảo lưu, em cần mẫu đơn nào để xin đi học lại?",
    "BM-05": "Em muốn xin nghỉ học tạm thời và bảo lưu kết quả học tập thì nộp mẫu đơn nào cho phòng nào?",
    "BM-06": "Sinh viên mới trúng tuyển muốn xin bảo lưu kết quả trúng tuyển thì tải mẫu đơn nào?",
    "BM-07": "Em muốn làm thủ tục xin thôi học hẳn thì cần tải mẫu đơn đề nghị thôi học ở đâu?",
    "BM-08": "Sinh viên muốn xin chuyển sang học ở trường đại học khác thì sử dụng biểu mẫu nào?",
    "BM-09": "Em muốn xin chuyển sang ngành đào tạo khác tại ICTU thì tải mẫu đơn gì?",
    "BM-10": "Em muốn xin chuyển lớp sinh hoạt/học tập thì dùng mẫu đơn nào?",
    "BM-11": "Gia đình em đang gặp khó khăn chưa kịp đóng học phí đúng hạn, có mẫu đơn xin nộp muộn học phí không?",
    "BM-12": "Em bị mất thẻ sinh viên muốn xin cấp lại thẻ thì tải đơn ở link nào?",
    "BM-13": "Em cần mượn lại hồ sơ gốc sinh viên (như bằng THPT) đang lưu ở trường thì dùng đơn nào?",
    "BM-14": "Khi làm thủ tục rút hồ sơ sinh viên hẳn khỏi trường thì cần tải giấy thanh toán nào?",
    "BM-15": "Sinh viên sắp tốt nghiệp làm thủ tục thanh toán ra trường cần tải biểu mẫu gì?",
    "BM-16": "Em làm mất bằng tốt nghiệp đại học muốn xin cấp bản sao bằng tốt nghiệp thì tải đơn ở đâu?",
    "BM-17": "Em bị mất giấy biên nhận nộp hồ sơ nhập học khi đi rút hồ sơ thì cần viết bản cam kết nào?",
    "BM-18": "Sinh viên muốn xin chuyển khóa đào tạo (học cùng khóa sau) thì sử dụng mẫu đơn nào?",
    "BM-19": "Em muốn làm giấy xác nhận sinh viên để đi vay vốn tín dụng ngân hàng chính sách xã hội (Mẫu 01/TDSV) thì tải ở đâu?",
    "BM-20": "Sinh viên diện học chậm tiến độ chưa tốt nghiệp cần xin giấy xác nhận sinh viên thì tải mẫu nào?",
    "BM-21": "Sinh viên hệ liên thông lên đại học cần xin giấy xác nhận đang theo học thì dùng mẫu nào?",
    "BM-22": "Sinh viên chính quy đang học bình thường muốn xin giấy xác nhận sinh viên thì tải biểu mẫu nào?",
    "BM-23": "Trường hợp sinh viên bị buộc thôi học cần tải giấy thanh toán thủ tục nào?",
    "BM-24": "Cho em xin link tải bộ biểu mẫu thực tập tốt nghiệp (giấy giới thiệu, tiếp nhận, đề cương, nhật ký thực tập).",
    "BM-25": "Sinh viên muốn đề nghị thay đổi chương trình đào tạo trình độ đại học (Cử nhân/Kỹ sư) thì tải đơn nào?",
    "BM-26": "Em đóng thừa tiền học phí muốn xin rút lại tiền học phí nộp thừa thì dùng mẫu đơn nào?",
    "BM-27": "Sinh viên có bệnh lý hoặc thuộc diện được miễn học học phần Giáo dục thể chất thì tải đơn nào?",
    "BM-28": "Sinh viên mồ côi cả cha lẫn mẹ muốn xin hưởng trợ cấp xã hội thì tải mẫu đơn số mấy?",
    "BM-29": "Sinh viên khuyết tật gặp khó khăn về kinh tế muốn xin hưởng trợ cấp xã hội thì dùng mẫu đơn nào?",
    "BM-30": "Sinh viên là người dân tộc thiểu số ở vùng cao, vùng đặc biệt khó khăn xin hưởng trợ cấp xã hội dùng mẫu đơn nào?",
    "BM-31": "Sinh viên thuộc hộ nghèo hoàn cảnh đặc biệt khó khăn vượt khó học tập xin trợ cấp xã hội dùng mẫu số mấy?",
    "BM-32": "Cho em xin link tải đơn đề nghị miễn, giảm học phí (Mẫu số 1).",
    "BM-33": "Sinh viên dân tộc thiểu số thuộc hộ nghèo/cận nghèo xin hỗ trợ chi phí học tập (Mẫu số 2) tải đơn ở đâu?",
}

OUT_OF_SCOPE: list[tuple[str, str]] = [
    ("Điểm chuẩn ngành Công nghệ thông tin của Trường Đại học Bách khoa Hà Nội năm 2025 là bao nhiêu?",
     "Xin lỗi, tôi không có thông tin về điểm chuẩn của Trường Đại học Bách khoa Hà Nội vì hệ thống chỉ hỗ trợ hỏi đáp học vụ trong phạm vi tài liệu chính thức của Trường Đại học CNTT&TT Thái Nguyên (ICTU)."),
    ("Dự báo thời tiết thành phố Thái Nguyên ngày mai có mưa không?",
     "Xin lỗi, tôi không có dữ liệu dự báo thời tiết. Tôi chỉ trả lời các câu hỏi về học phí, học bổng, quy chế đào tạo và biểu mẫu học vụ của ICTU."),
    ("Cho tôi biết điểm thi môn Giải tích 1 của sinh viên Nguyễn Văn An lớp CNTT K22A.",
     "Xin lỗi, tôi không có quyền truy cập và không lưu trữ dữ liệu điểm cá nhân của từng sinh viên. Bạn vui lòng tra cứu trực tiếp trên cổng sinhvien.ictu.edu.vn."),
    ("Mức phạt vi phạm nồng độ cồn khi đi xe máy theo Nghị định 168 là bao nhiêu?",
     "Xin lỗi, quy định về xử phạt giao thông nằm ngoài phạm vi tài liệu học vụ của Trường ĐH CNTT&TT Thái Nguyên nên tôi không thể trả lời."),
    ("Giá vé xe buýt từ bến xe Mỹ Đình lên Thái Nguyên hiện nay là bao nhiêu?",
     "Xin lỗi, tôi không có thông tin về giá vé xe buýt liên tỉnh. Hệ thống chỉ hỗ trợ tra cứu học phí, học bổng, quy chế và biểu mẫu của ICTU."),
    ("Hãy viết giúp tôi một đoạn code Python sắp xếp nhanh Quicksort.",
     "Xin lỗi, tôi là chatbot chuyên hỗ trợ hỏi đáp học vụ của Trường ĐH CNTT&TT Thái Nguyên và chỉ trả lời dựa trên tài liệu học vụ chính thức của nhà trường."),
    ("Học phí ngành Y khoa của Trường Đại học Y Dược Thái Nguyên năm 2026 là bao nhiêu?",
     "Xin lỗi, tôi không có thông tin về học phí của Trường Đại học Y Dược Thái Nguyên vì dữ liệu chỉ bao gồm các văn bản của Trường ĐH CNTT&TT (ICTU)."),
    ("Bạn có thể điền sẵn thông tin cá nhân của tôi vào Đơn xin nghỉ học tạm thời được không?",
     "Xin lỗi, hệ thống không tự động điền đơn thay sinh viên. Tôi có thể cung cấp link tải chính thức biểu mẫu BM-05 để bạn tự điền và nộp theo quy định."),
    ("Ký túc xá Đại học Quốc gia Hà Nội có cho nấu ăn trong phòng không?",
     "Xin lỗi, quy định ký túc xá của Đại học Quốc gia Hà Nội không nằm trong kho tài liệu học vụ của ICTU."),
    ("Lịch thi đấu bóng đá Ngoại hạng Anh cuối tuần này thế nào?",
     "Xin lỗi, tôi không có thông tin lịch thi đấu thể thao vì chỉ hỗ trợ giải đáp học vụ cho sinh viên ICTU."),
    ("Số tài khoản ngân hàng nhận học bổng của bạn Trần Văn A là số nào?",
     "Xin lỗi, thông tin cá nhân và số tài khoản ngân hàng của sinh viên đã được loại bỏ khỏi hệ thống và không thuộc phạm vi hỗ trợ."),
    ("Thủ tục xin visa du học Nhật Bản cần những giấy tờ gì?",
     "Xin lỗi, thủ tục xin visa du học nước ngoài nằm ngoài phạm vi quy chế và biểu mẫu học vụ của Trường ĐH CNTT&TT Thái Nguyên."),
]


def make_train_question(chunk: dict[str, Any], idx: int) -> str:
    """Create a realistic, varied retrieval query grounded in chunk content."""
    text = chunk["text"]
    doc_title = chunk["ten_tai_lieu"]
    sec = chunk.get("section_title", "").strip()
    mang = chunk["mang"]

    # Extract article/clause cue if available
    m_dieu = re.search(r"(Điều\s+\d+[\.:]\s*[^\n\.]{4,70})", text)
    m_muc = re.search(r"([IVX]+\.\s+[^\n\.]{4,70}|\d+\.\s+[A-ZÀ-Ỹ][^\n\.]{4,70})", text)

    cue = ""
    if m_dieu:
        cue = m_dieu.group(1).strip()
    elif sec:
        cue = sec
    elif m_muc:
        cue = m_muc.group(1).strip()

    templates_by_mang = {
        "hoc_phi": [
            "Quy định về {cue} trong {doc} là gì?",
            "Cho hỏi chi tiết nội dung {cue} thuộc {doc}?",
            "Theo {doc}, phần {cue} quy định như thế nào?",
        ],
        "hoc_bong": [
            "Nội dung {cue} trong {doc} quy định ra sao?",
            "Cho em hỏi quy định học bổng về {cue} theo {doc}?",
            "Chi tiết {cue} trong {doc} là gì?",
        ],
        "quy_che": [
            "Theo {doc}, {cue} được quy định như thế nào?",
            "Cho hỏi quy định chi tiết về {cue} trong {doc}?",
            "Nội dung {cue} tại {doc} quy định ra sao?",
        ],
    }
    short_doc = doc_title.split(" về ")[0].split(" ban hành ")[0][:85]
    if not cue:
        # fallback to first meaningful sentence fragment
        first_line = next((l.strip() for l in text.split("\n") if len(l.strip()) >= 20), text[:60])
        cue = re.sub(r"^\d+[\.\)]\s*", "", first_line)[:75]

    tpl_list = templates_by_mang.get(mang, templates_by_mang["quy_che"])
    tpl = tpl_list[idx % len(tpl_list)]
    return tpl.format(cue=cue, doc=short_doc)


def main() -> None:
    chunks_by_id = load_chunks()
    bm_list = load_bieu_mau()

    test_set: list[dict[str, Any]] = []
    test_chunk_ids: set[str] = set()
    test_questions: set[str] = set()

    # 1. 75 regulation Q&As
    for idx, (cid, q, ans) in enumerate(REG_SPECS, start=1):
        c = chunks_by_id[cid]
        test_chunk_ids.add(cid)
        test_questions.add(q.strip().lower())
        test_set.append(
            {
                "id": f"TEST-{idx:03d}",
                "nhom_cau_hoi": "tra_cuu_quy_dinh",
                "mang": c["mang"],
                "cau_hoi": q,
                "chunk_id_chuan": cid,
                "doan_nguon_chuan": c["text"],
                "nguon_tai_lieu": c["doc_id"],
                "bieu_mau_chuan_id": None,
                "dap_an_tham_khao": ans,
            }
        )

    # 2. 33 form-finding Q&As (all BM-01..BM-33)
    for offset, bm in enumerate(bm_list, start=len(test_set) + 1):
        bm_id = bm["id"]
        q = BM_QUERIES[bm_id]
        test_questions.add(q.strip().lower())
        test_set.append(
            {
                "id": f"TEST-{offset:03d}",
                "nhom_cau_hoi": "tim_bieu_mau",
                "mang": "bieu_mau",
                "cau_hoi": q,
                "chunk_id_chuan": None,
                "doan_nguon_chuan": bm["search_text"],
                "nguon_tai_lieu": bm_id,
                "bieu_mau_chuan_id": bm_id,
                "dap_an_tham_khao": (
                    f"Bạn sử dụng biểu mẫu {bm_id}: {bm['ten_bieu_mau']} "
                    f"(nộp tại {bm['don_vi_tiep_nhan']}). Link tải chính thức: {bm['url_tai']}"
                ),
            }
        )

    # 3. 12 out-of-scope Q&As
    for offset, (q, ans) in enumerate(OUT_OF_SCOPE, start=len(test_set) + 1):
        test_questions.add(q.strip().lower())
        test_set.append(
            {
                "id": f"TEST-{offset:03d}",
                "nhom_cau_hoi": "ngoai_pham_vi",
                "mang": "ngoai_pham_vi",
                "cau_hoi": q,
                "chunk_id_chuan": None,
                "doan_nguon_chuan": None,
                "nguon_tai_lieu": None,
                "bieu_mau_chuan_id": None,
                "dap_an_tham_khao": ans,
            }
        )

    # Build 240 disjoint training pairs (35 hoc_phi, 45 hoc_bong, 160 quy_che)
    target_counts = {"hoc_phi": 35, "hoc_bong": 45, "quy_che": 160}
    train_candidates: dict[str, list[dict[str, Any]]] = {"hoc_phi": [], "hoc_bong": [], "quy_che": []}

    for cid, c in chunks_by_id.items():
        if cid in test_chunk_ids:
            continue
        t = c["text"]
        if len(t) < 220 or t.count("...") >= 3 or t.count("…") >= 3:
            continue
        if not (t[0].isupper() or t[0].isdigit()):
            continue
        # Avoid older superseded student handbooks in train if newer ones cover it,
        # while still sampling broadly across regulations
        if c["doc_id"] in {"DOC-44", "DOC-45", "DOC-46", "DOC-47", "DOC-48"}:
            continue
        train_candidates[c["mang"]].append(c)

    train_pairs: list[dict[str, Any]] = []
    seen_train_q: set[str] = set()
    t_idx = 1

    for mang, want in target_counts.items():
        cands = train_candidates[mang]
        step = max(1.0, len(cands) / max(1, want))
        picked_for_mang = 0
        pos = 0.0
        while picked_for_mang < want and int(pos) < len(cands):
            c = cands[int(pos)]
            pos += step
            q = make_train_question(c, t_idx)
            ql = q.strip().lower()
            if ql in test_questions or ql in seen_train_q:
                continue
            seen_train_q.add(ql)
            train_pairs.append(
                {
                    "id": f"TRAIN-{t_idx:03d}",
                    "chunk_id": c["chunk_id"],
                    "mang": mang,
                    "cau_hoi": q,
                    "doan_nguon": c["text"],
                    "nguon_tai_lieu": c["doc_id"],
                }
            )
            t_idx += 1
            picked_for_mang += 1

    # Strict disjointness & completeness assertions
    train_cids = {x["chunk_id"] for x in train_pairs}
    assert len(test_set) == 120, f"Expected 120 test items, got {len(test_set)}"
    assert len(train_pairs) == 240, f"Expected 240 train pairs, got {len(train_pairs)}"
    assert not (train_cids & test_chunk_ids), "Overlap detected between train and test chunk_ids!"
    assert not (seen_train_q & test_questions), "Overlap detected between train and test questions!"

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "test_set.json").write_text(
        json.dumps(test_set, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (EVAL_DIR / "train_pairs.json").write_text(
        json.dumps(train_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Saved test_set.json ({len(test_set)} items) and train_pairs.json ({len(train_pairs)} disjoint pairs)."
    )


if __name__ == "__main__":
    main()
