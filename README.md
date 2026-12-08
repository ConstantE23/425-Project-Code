Written by Erick Constant:

How to run:

First need to install GHIDRA and JDK 25 and then export it.

Find the files that you wish to decompile and make sure they are an executable form. Put them into a folder 

Run python3 decompile.py folder_of_malware folder_to_save_output

training:


Select the files you want to take out put them into a folder


Run python train.py folder_of_malware folder_of_clean_code

#Note the files for train.py needs to be changed to work directly ontop of the hardware you have available. 

inference:

Turn the decompiled files into concepts with 

python3 make_concepts.py folder_with_decompiled_code output_folder_for_concepts

Turn the concepts into embeddings with

lcm embed output_folder_for_concepts model/ae/checkpoint_best.pt output_folder_for_embeddings

Scan the embeddings and save the results with

lcm scan model/detect output_folder_for_embeddings > scan.json

#Note the files for generate_train_data.py needs to be changed to work directly ontop of the hardware you have available. 