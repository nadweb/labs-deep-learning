import torch.nn as nn
from torchvision.transforms import v2

# Xây dựng model CNN  
class FashionMinistCNN (  nn.Module ) :  
    def __init__ ( self )  :  
        super().__init__  ( ) # Kế thừa hàm khởi tạo mặc định của class cha   

        # Khối Augmentation chạy trực tiếp trên GPU (chỉ kích hoạt khi model.train())
        self.augment = v2.Compose([
            v2.RandomAffine(
                degrees=15,              # Xoay nhẹ trong khoảng [-15, 15] độ
                translate=(0.1, 0.1),    # Dịch chuyển ngang/dọc tối đa 10%
                scale=(0.9, 1.1)         # Phóng to/thu nhỏ từ 90% - 110%
            ),
            v2.RandomErasing(p=0.2, scale=(0.02, 0.1))  # Che ngẫu nhiên một vùng nhỏ
        ])




        # Chuẩn bị các thành phần quan trọng để xây dựng model CNN 
        self.conv1 = nn.Conv2d ( in_channels= 1 , out_channels= 32, kernel_size= 3, padding= 1 )  
        self.conv2 = nn.Conv2d ( in_channels= 32, out_channels= 64, kernel_size= 3, padding= 1  )  
        self.relu =  nn.ReLU ( )
        self.maxpooling = nn.MaxPool2d ( kernel_size= 2 ) 
        self.flatten  = nn.Flatten ( )
        self.fc1 = nn.Linear ( 3136, 128)  # Lớp fully connected 1  
        self.dropout = nn.Dropout ( 0.5) # Để tránh overfit    
        self.output = nn.Linear (128 ,  10 ) # trả về 10 logits ( Không dùng softmax  ) 
        # Vì softmax đã được tích hợp sẳn trong loss function   

    def forward ( self , X ) :   
        
        # Augmentation data : chỉ áp dụng khi trainign  
        if ( self.training ) : # Thuộc tính có sẳn kế thừa modue nn 
            X = self.augment ( X )
        # Convolutional layer 1 : learn basic pattern    
        predict =  self.conv1 (X)   
        predict =  self.relu (predict)   
        predict  = self.maxpooling (predict) # max pooling data  

        # convolutional layer 2 
        predict = self.conv2 (predict ) 
        predict = self.relu  ( predict)  
        predict = self.maxpooling (predict)  # max pooling data 


        # flatten predict để chuẩn bị cho Neural Network   
        predict   = self.flatten ( predict )   

        # Lớp fully connected  
        predict = self.fc1 ( predict )  
        predict = self.relu ( predict )  
        predict = self.dropout ( predict ) # Tắt 50% số lượng nơ-ron  

        # Lớp đầu ra với 10 logits tượng với 10 lables  
        predict = self.output ( predict ) 

        return   predict