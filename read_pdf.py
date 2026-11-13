import pymupdf
pdf_path = "/Users/ruochen/Documents/GitHub/空间物理agent/papers/Fu 等 - 2019 - Evidence of Magnetic Nulls in Electron Diffusion Region.pdf"
document = pymupdf.open(pdf_path)
print("PDF页数：",len(document))
first_page = document[0]
# page_text = first_page.get_text("text") # 括号中text值得是输出纯文本
# print(page_text)
blocks = first_page.get_text("blocks")

# print(blocks[0]) #输出为(172.51649475097656, 115.116455078125, 533.7369384765625, 130.11656188964844, Evidence of Magnetic Nulls in Electron Diffusion Region\n', 0, 0)，分别是：文字块左上角、右下角坐标，文字内容，块编号、块类型为文本（不表示为标题）
for block in blocks:
    print("块编号：",block[5])
    print(block[4])

document.close
