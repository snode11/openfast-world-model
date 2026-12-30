! SPDX-License-Identifier: Apache-2.0
module FAST_Farm_WorldModel_IO
   use FAST_Farm_WorldModel
   use FAST_Farm_WorldModel_Physics
   use FAST_Farm_WorldModel_Wind, only: WindSection, read_wind_section, same_grid, zero_wind, write_wind_gradient
   use FAST_Farm_WorldModel_Aero, only: AeroModel, naero
   use FAST_Farm_WorldModel_Blade, only: blade_sizes, make_blade
   use iso_fortran_env, only: iostat_end, error_unit
   use ieee_arithmetic
   implicit none
   private
   public :: world_model_cli
   integer, parameter :: line_size = 262144
   type Table
      character(48), allocatable :: name(:)
      real(wp), allocatable :: data(:,:)
   end type

   ! One model with its drivers and initial state, as a function of stiffness.
   type, abstract :: Response
      real(wp) :: dt, hmin, hmax
      character(48), allocatable :: output_name(:)
      real(wp), allocatable :: output_scale(:)
      type(Table) :: u, du
   contains
      procedure(run_response), deferred :: run
   end type
   abstract interface
      subroutine run_response(self,h,dh,y,dy)
         import :: Response, wp
         class(Response), intent(in) :: self
         real(wp), intent(in) :: h,dh
         real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      end subroutine
   end interface
   type, extends(Response) :: ModalResponse
      type(ModalModel) :: m
      type(ModeState) :: x0(2),dx0(2)
   contains
      procedure :: run => run_modal
   end type
   type, extends(Response) :: PhysicsResponse
      type(RotorModel) :: m
      type(RotorState) :: x0,dx0
      logical :: static = .true.
   contains
      procedure :: run => run_physics
   end type
contains
   subroutine fail(message)
      character(*), intent(in) :: message
      write(error_unit,'(a)') 'FAST.Farm world model: '//trim(message)
      error stop 2
   end subroutine

   function arg(index) result(s)
      integer, intent(in) :: index
      character(:), allocatable :: s
      integer :: n, status
      call get_command_argument(index, length=n, status=status)
      if (status/=0 .or. n==0) call fail('missing command argument')
      allocate(character(n)::s)
      call get_command_argument(index,s,status=status)
      if (status/=0) call fail('invalid command argument')
   end function

   logical function valid_name(s)
      character(*), intent(in) :: s
      character(*), parameter :: letters='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
      valid_name = len_trim(s)>0
      if (valid_name) valid_name = index(letters,s(1:1))>0 .and. verify(trim(s),letters//'0123456789_')==0
   end function

   integer function fields(line,names)
      character(*), intent(in) :: line
      character(48), optional, intent(out) :: names(:)
      integer :: i, first, n
      logical :: white
      fields=0
      first=0
      n=len_trim(line)
      do i=1,n+1
         white=.true.
         if (i<=n) white=iachar(line(i:i))<=32
         if (.not.white .and. first==0) first=i
         if (white .and. first>0) then
            fields=fields+1
            if (present(names)) then
               if (fields>size(names) .or. i-first>len(names)) call fail('invalid column name')
               names(fields)=line(first:i-1)
            end if
            first=0
         endif
      end do
   end function

   subroutine record(unit,line)
      integer, intent(in) :: unit
      character(*), intent(out) :: line
      integer :: ios
      read(unit,'(a)',iostat=ios) line
      if (ios/=0) call fail('incomplete input record')
      if (len_trim(line)==len(line)) call fail('input record too long')
   end subroutine

   real(wp) function number(s)
      character(*), intent(in) :: s
      integer :: ios
      if (len_trim(s)==0 .or. verify(trim(s),'0123456789.EeDd+-')/=0) call fail('invalid numeric argument')
      read(s,*,iostat=ios) number
      if (ios/=0) call fail('invalid number: '//s)
      if (.not.ieee_is_finite(number)) call fail('nonfinite number: '//s)
   end function

   subroutine numbers(line,v,missing)
      character(*), intent(in) :: line
      real(wp), intent(out) :: v(:)
      logical, intent(in) :: missing
      integer :: ios
      character(*), parameter :: numeric='0123456789.EeDd+- '//achar(9)//achar(13)
      if (fields(line)/=size(v)) call fail('unexpected number of numeric fields')
      if (verify(trim(line),numeric//'NaAn')/=0) call fail('invalid numeric record')
      read(line,*,iostat=ios) v
      if (ios/=0) call fail('invalid numeric record')
      if (missing) then
         if (any(.not.ieee_is_finite(v) .and. .not.ieee_is_nan(v))) call fail('infinite observation')
      else
         if (.not.all(ieee_is_finite(v))) call fail('nonfinite input')
      endif
   end subroutine

   subroutine vector(unit,v)
      integer, intent(in) :: unit
      real(wp), intent(out) :: v(:)
      character(line_size) :: line
      call record(unit,line)
      call numbers(line,v,.false.)
   end subroutine

   subroutine open_read(path,unit)
      character(*), intent(in) :: path
      integer, intent(out) :: unit
      integer :: ios
      open(newunit=unit,file=path,status='old',action='read',iostat=ios)
      if (ios/=0) call fail('cannot open '//path)
   end subroutine

   subroutine open_new(path,unit,discard_on_failure)
      character(*), intent(in) :: path
      integer, intent(out) :: unit
      integer, optional, intent(in) :: discard_on_failure
      integer :: ios
      open(newunit=unit,file=path,status='new',action='write',iostat=ios)
      if (ios/=0) then
         if (present(discard_on_failure)) close(discard_on_failure,status='delete')
         call fail('output exists or cannot be created: '//path)
      endif
   end subroutine

   subroutine finish_file(unit)
      integer, intent(in) :: unit
      integer :: ios
      character(1) :: extra
      read(unit,'(a)',iostat=ios) extra
      if (ios/=iostat_end) call fail('unexpected record at end of file')
      close(unit)
   end subroutine

   subroutine load_model(path,m)
      character(*), intent(in) :: path
      type(ModalModel), intent(out) :: m
      character(line_size) :: line
      character(48) :: parts(3)
      integer :: unit, k, n
      real(wp) :: row(3)
      call open_read(path,unit)
      call record(unit,line)
      if (trim(line)/='FASTFARM_MODAL_2') call fail('unsupported model format')
      call vector(unit,row)
      if (any(row<0) .or. any(row>[64,20,256])) call fail('model dimensions out of range')
      if (any(row/=aint(row)) .or. any(row(:2)<1)) call fail('invalid model dimensions')
      m%nm=int(row(1)); m%nu=int(row(2)); m%ny=int(row(3))
      m%nf=1+2*m%nu; m%nb=m%nf*(1+2*m%nm)
      call vector(unit,row)
      m%dt=row(1); m%hmin=row(2); m%hmax=row(3)
      if (m%dt<=0 .or. m%hmin<=-1 .or. m%hmin>=m%hmax) call fail('invalid dt or stiffness range')
      allocate(m%frequency(m%nm),m%damping(m%nm),m%participation(m%nm))
      allocate(m%input_name(m%nu),m%center(m%nu),m%scale(m%nu))
      allocate(m%output_name(m%ny),m%output_scale(m%ny),m%w(m%ny,m%nb),m%wd(m%ny,m%nb),m%wh(m%ny,m%nb))
      do k=1,m%nu
         call record(unit,line)
         n=fields(line,parts)
         if (n/=3) call fail('invalid input metadata')
         m%input_name(k)=parts(1); m%center(k)=number(trim(parts(2))); m%scale(k)=number(trim(parts(3)))
         if (.not.valid_name(parts(1)) .or. parts(1)=='Time' .or. m%scale(k)<=0) call fail('invalid input channel')
         if (any(m%input_name(:k-1)==parts(1))) call fail('duplicate input name')
      end do
      do k=1,m%ny
         call record(unit,line)
         n=fields(line,parts)
         if (n/=2) call fail('invalid output metadata')
         m%output_name(k)=parts(1); m%output_scale(k)=number(trim(parts(2)))
         if (.not.valid_name(parts(1)) .or. parts(1)=='Time' .or. m%output_scale(k)<=0) call fail('invalid output channel')
         if (any(m%output_name(:k-1)==parts(1))) call fail('duplicate output name')
      end do
      do k=1,m%nm
         call vector(unit,row)
         if (row(1)<=0 .or. row(1)*m%dt>=0.5_wp .or. row(2)<=0 .or. row(3)<0 .or. row(3)>1) &
            call fail('invalid modal frequency, damping or participation')
         m%frequency(k)=row(1); m%damping(k)=row(2); m%participation(k)=row(3)
      end do
      do k=1,m%ny
         call vector(unit,m%w(k,:))
         call vector(unit,m%wd(k,:))
         call vector(unit,m%wh(k,:))
      end do
      call finish_file(unit)
   end subroutine

   subroutine load_table(path,missing,t)
      character(*), intent(in) :: path
      logical, intent(in) :: missing
      type(Table), intent(out) :: t
      character(line_size) :: line
      integer :: u,n,k,cols,ios
      call open_read(path,u)
      call record(u,line)
      cols=fields(line)
      if (cols<2 .or. cols>257) call fail('invalid table column count')
      allocate(t%name(cols))
      k=fields(line,t%name)
      if (t%name(1)/='Time') call fail('first table column must be Time')
      do k=1,cols
         if (.not.valid_name(t%name(k)) .or. any(t%name(:k-1)==t%name(k))) call fail('invalid or duplicate column')
      end do
      n=0
      do
         read(u,'(a)',iostat=ios) line
         if (ios==iostat_end) exit
         if (ios/=0 .or. len_trim(line)==len(line)) call fail('cannot read table')
         n=n+1
      end do
      if (n<1) call fail('empty time series')
      rewind(u); call record(u,line)
      allocate(t%data(cols,n))
      do k=1,n
         call record(u,line)
         call numbers(line,t%data(:,k),missing)
      end do
      close(u)
      if (.not.all(ieee_is_finite(t%data(1,:)))) call fail('nonfinite time')
   end subroutine

   subroutine drivers(m,t)
      type(ModalModel), intent(in) :: m
      type(Table), intent(in) :: t
      integer :: n
      if (size(t%name)/=m%nu+1) call fail('unexpected driver count')
      if (any(t%name(2:)/=m%input_name)) call fail('driver names/order differ from model')
      n=size(t%data,2)
      if (any(abs(t%data(1,2:n)-t%data(1,1:n-1)-m%dt)>1.e-6_wp*m%dt)) call fail('time step differs from model')
   end subroutine

   subroutine same_times(t,u,dt)
      type(Table), intent(in) :: t,u
      real(wp), intent(in) :: dt
      if (size(t%data,2)/=size(u%data,2)) call fail('different time series lengths')
      if (any(abs(t%data(1,:)-u%data(1,:))>dt*1.e-6_wp)) call fail('different time stamps')
   end subroutine

   subroutine load_state(path,m,x)
      character(*), intent(in) :: path
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(inout) :: x(2)
      integer :: u,k,b
      real(wp) :: dims(2)
      character(100) :: header
      call open_read(path,u)
      call record(u,header)
      if (header/='FASTFARM_MODAL_STATE_2') call fail('invalid initial state')
      call vector(u,dims)
      if (any(dims/=[m%nf,m%nm])) call fail('state dimensions differ from model')
      do b=1,2
         do k=1,m%nm
            call vector(u,x(b)%q(:,k))
            call vector(u,x(b)%v(:,k))
         end do
      end do
      call finish_file(u)
   end subroutine

   subroutine save_state(path,m,x)
      character(*), intent(in) :: path
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(in) :: x(2)
      integer :: u
      call open_new(path,u)
      call state_records(u,m,x)
      close(u)
   end subroutine

   subroutine state_records(u,m,x)
      integer, intent(in) :: u
      type(ModalModel), intent(in) :: m
      type(ModeState), intent(in) :: x(2)
      integer :: k,b
      write(u,'(a)') 'FASTFARM_MODAL_STATE_2'
      write(u,'(2(i0,1x))') m%nf,m%nm
      do b=1,2
         do k=1,m%nm
            write(u,'(*(es24.16e3,1x))') x(b)%q(:,k)
            write(u,'(*(es24.16e3,1x))') x(b)%v(:,k)
         end do
      end do
   end subroutine

   subroutine simulate(m,h,dh,u,du,x0,dx0,features,y,dy,last)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h,dh
      type(Table), intent(in) :: u,du
      type(ModeState), intent(in) :: x0(2),dx0(2)
      logical, intent(in) :: features
      real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      type(ModeState), intent(out) :: last(2)
      type(ModeState) :: dx(2)
      real(wp) :: f(m%nf),df(m%nf),prev(m%nf),dprev(m%nf),phi(m%nb),dphi(m%nb),base(m%nb),dbase(m%nb)
      integer :: i,n,cols
      last=x0; dx=dx0
      n=size(u%data,2); cols=merge(3*m%nb,m%ny,features)
      allocate(y(cols,n),dy(cols,n))
      do i=1,n
         call input_features(m,u%data(2:,i),du%data(2:,i),f,df)
         if (i>1) then
            call advance(m,0._wp,0._wp,(prev+f)/2,(dprev+df)/2,last(1),dx(1))
            call advance(m,h,dh,(prev+f)/2,(dprev+df)/2,last(2),dx(2))
         endif
         call basis(m,last(1),f,base)
         call basis(m,dx(1),df,dbase)
         call basis(m,last(2),f,phi)
         call basis(m,dx(2),df,dphi)
         if (features) then
            y(:,i)=[base,phi-base,h*phi]; dy(:,i)=[dbase,dphi-dbase,dh*phi+h*dphi]
         else
            call observe(m,h,dh,base,dbase,phi,dphi,y(:,i),dy(:,i))
         endif
         prev=f; dprev=df
      end do
      if (.not.all(ieee_is_finite(y)) .or. .not.all(ieee_is_finite(dy))) call fail('nonfinite prediction or tangent')
   end subroutine

   subroutine write_series(path,names,t,y,dy,features)
      character(*), intent(in) :: path
      character(48), intent(in) :: names(:)
      type(Table), intent(in) :: t
      real(wp), intent(in) :: y(:,:),dy(:,:)
      logical, intent(in) :: features
      integer :: i,u
      call open_new(path,u)
      write(u,'(a)',advance='no') 'Time'
      if (features) then
         do i=1,size(y,1)
            write(u,'(1x,a,i0)',advance='no') 'f',i
         end do
      else
         do i=1,size(names)
            write(u,'(1x,a)',advance='no') trim(names(i))
         end do
         do i=1,size(names)
            write(u,'(1x,a)',advance='no') 'd_'//trim(names(i))
         end do
      endif
      write(u,'()')
      do i=1,size(y,2)
         if (features) then
            write(u,'(*(es24.16e3,1x))') t%data(1,i),y(:,i)
         else
            write(u,'(*(es24.16e3,1x))') t%data(1,i),y(:,i),dy(:,i)
         endif
      end do
      close(u)
   end subroutine

   subroutine channel_indices(names,t,ids)
      character(48), intent(in) :: names(:)
      type(Table), intent(in) :: t
      integer, intent(out) :: ids(:)
      integer :: j,k
      do j=1,size(ids)
         ids(j)=0
         do k=1,size(names)
            if (t%name(j+1)==names(k)) ids(j)=k
         end do
         if (ids(j)==0) call fail('unknown output channel: '//trim(t%name(j+1)))
      end do
   end subroutine

   subroutine adjoint(m,h,u,du,x0,dx0,cot,path)
      type(ModalModel), intent(in) :: m
      real(wp), intent(in) :: h
      type(Table), intent(in) :: u,du,cot
      type(ModeState), intent(in) :: x0(2),dx0(2)
      character(*), intent(in) :: path
      type(ModeState) :: last(2), adj(2)
      real(wp), allocatable :: pred(:,:),sens(:,:),gu(:,:)
      real(wp) :: seed(m%ny),b0(m%nb),bh(m%nb),mat(m%nb),carry(m%nf),bar(m%nf),mid(m%nf),scaled(m%nu),gh
      integer :: ids(size(cot%name)-1),i,j,n,out
      call same_times(u,cot,m%dt)
      call channel_indices(m%output_name,cot,ids)
      ! One forward stiffness direction and one reverse state/input sweep cover the complete loss.
      call simulate(m,h,1._wp,u,du,x0,dx0,.false.,pred,sens,last)
      n=size(u%data,2)
      allocate(gu(m%nu,n))
      do j=1,2
         call initialize_state(m,adj(j))
      end do
      gh=0; carry=0
      do i=n,1,-1
         seed=0
         seed(ids)=cot%data(2:,i)
         gh=gh+dot_product(seed,sens(:,i))
         mat=matmul(seed,m%wd)
         b0=matmul(seed,m%w)-mat
         bh=mat+h*matmul(seed,m%wh)
         bar=carry
         call add_basis_adjoint(m,b0,adj(1),bar)
         call add_basis_adjoint(m,bh,adj(2),bar)
         if (i>1) then
            mid=0
            call reverse_step(m,0._wp,adj(1),mid)
            call reverse_step(m,h,adj(2),mid)
            carry=mid/2
            bar=bar+carry
         endif
         scaled=(u%data(2:,i)-m%center)/m%scale
         gu(:,i)=(bar(2:1+m%nu)+bar(2+m%nu:)*(1-tanh(scaled)**2))/m%scale
      end do
      if (.not.ieee_is_finite(gh) .or. .not.all(ieee_is_finite(gu))) call fail('nonfinite adjoint')
      do j=1,2
         if (.not.all(ieee_is_finite(adj(j)%q)) .or. .not.all(ieee_is_finite(adj(j)%v))) call fail('nonfinite state adjoint')
      end do
      call open_new(path,out)
      write(out,'(a)') 'FASTFARM_MODAL_ADJOINT_1'
      write(out,'(a,1x,es24.16e3)') 'd_stiffness',gh
      write(out,'(i0)') n
      write(out,'(a)',advance='no') 'Time'
      do j=1,m%nu
         write(out,'(1x,a)',advance='no') trim(m%input_name(j))
      end do
      write(out,'()')
      do i=1,n
         write(out,'(*(es24.16e3,1x))') u%data(1,i),gu(:,i)
      end do
      call state_records(out,m,adj)
      close(out)
   end subroutine

   subroutine run_modal(self,h,dh,y,dy)
      class(ModalResponse), intent(in) :: self
      real(wp), intent(in) :: h,dh
      real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      type(ModeState) :: last(2)
      call simulate(self%m,h,dh,self%u,self%du,self%x0,self%dx0,.false.,y,dy,last)
   end subroutine

   subroutine estimate(m,h,obs,relative,path)
      class(Response), intent(in) :: m
      real(wp), intent(inout) :: h
      type(Table), intent(in) :: obs
      logical, intent(in) :: relative
      character(*), intent(in) :: path
      real(wp), allocatable :: ref(:,:), tmp(:,:), pred(:,:), sens(:,:)
      integer :: ids(size(obs%name)-1),nobs,iteration,trial,out
      real(wp) :: loss,gradient,curvature,initial,proposal,candidate,closs,cgrad,ccurv,tol
      logical :: converged
      call same_times(m%u,obs,m%dt)
      call channel_indices(m%output_name,obs,ids)
      nobs=count(ieee_is_finite(obs%data(2:,:)))
      if (nobs==0) call fail('no finite observations')
      if (relative) then
         if (m%hmin>0 .or. m%hmax<0) call fail('healthy reference outside model range')
         call m%run(0._wp,0._wp,ref,tmp)
      endif
      call objective(h,loss,gradient,curvature)
      initial=loss
      converged=.false.
      do iteration=1,40
         if (curvature<=1.e-20_wp) call fail('stiffness is unobservable on the supplied channels')
         proposal=max(m%hmin,min(m%hmax,h-gradient/curvature))
         tol=1.e-9_wp*(1+abs(h))
         if (abs(proposal-h)<=tol) then
            converged=.true.
            exit
         endif
         do trial=0,23
            candidate=h+(proposal-h)*0.5_wp**trial
            call objective(candidate,closs,cgrad,ccurv)
            if (closs<=loss) exit
         end do
         if (trial>23) exit
         h=candidate; loss=closs; gradient=cgrad; curvature=ccurv
      end do
      if (.not.converged) call fail('stiffness inversion did not converge')
      call open_new(path,out)
      write(out,'(a)') 'stiffness initial_loss final_loss rms_sensitivity observations at_bound'
      write(out,'(4(es24.16e3,1x),i0,1x,i0)') h,initial,loss,sqrt(curvature),nobs, &
         merge(1,0,h==m%hmin .or. h==m%hmax)
      close(out)
   contains
      subroutine objective(health,value,grad,curv)
         real(wp), intent(in) :: health
         real(wp), intent(out) :: value,grad,curv
         real(wp) :: residual,slope
         integer :: i,j,k
         call m%run(health,1._wp,pred,sens)
         value=0; grad=0; curv=0
         do i=1,size(pred,2)
            do j=1,size(ids)
               if (ieee_is_nan(obs%data(j+1,i))) cycle
               k=ids(j)
               residual=pred(k,i)-obs%data(j+1,i)
               if (relative) residual=residual-ref(k,i)
               residual=residual/m%output_scale(k)
               slope=sens(k,i)/m%output_scale(k)
               value=value+residual**2
               grad=grad+residual*slope
               curv=curv+slope**2
            end do
         end do
         value=value/nobs; grad=grad/nobs; curv=curv/nobs
         if (.not.all(ieee_is_finite([value,grad,curv]))) call fail('nonfinite inverse objective')
      end subroutine
   end subroutine

   subroutine unsupported(header,reason)
      character(*), intent(in) :: header,reason
      write(error_unit,'(a)') 'unsupported '//trim(header)//': '//reason
      error stop 2
   end subroutine

   logical function is_physics(path)
      character(*), intent(in) :: path
      character(line_size) :: line
      integer :: u
      call open_read(path,u)
      call record(u,line)
      close(u)
      select case (line)
      case ('FASTFARM_PHYSICS_1')
         call unsupported(line,'missing shaft parameters, rebuild the model')
      case ('FASTFARM_PHYSICS_2')
         call unsupported(line,'missing edge mode 2, rebuild the model')
      case ('FASTFARM_PHYSICS_3')
         call unsupported(line,'missing yaw parameters, rebuild the model with build_physics.py')
      case ('FASTFARM_PHYSICS_ADJOINT_3')
         call unsupported(line,'missing yaw gradients, rerun adjoint with a version 4 model')
      end select
      is_physics=trim(line)=='FASTFARM_PHYSICS_4'
   end function

   ! Record holding a keyword and values.
   subroutine keyed(unit,key,v)
      integer, intent(in) :: unit
      character(*), intent(in) :: key
      real(wp), intent(out) :: v(:)
      character(line_size) :: line
      call record(unit,line)
      if (index(line,key//' ')/=1) call fail('expected physics record: '//key)
      call numbers(line(len(key)+1:),v,.false.)
   end subroutine

   subroutine matrix(unit,key,a)
      integer, intent(in) :: unit
      character(*), intent(in) :: key
      real(wp), intent(out) :: a(:,:)
      character(line_size) :: line
      integer :: i
      call record(unit,line)
      if (trim(line)/=key) call fail('expected physics matrix: '//key)
      do i=1,size(a,1)
         call vector(unit,a(i,:))
      end do
   end subroutine

   subroutine load_physics(path,m)
      character(*), intent(in) :: path
      type(RotorModel), intent(out) :: m
      real(wp), parameter :: degree=acos(-1._wp)/180
      character(48) :: parts(4+nmode)
      character(line_size) :: line
      real(wp) :: v(3),yaw(7),count(1),values(sum(blade_sizes))
      logical :: computed,moment
      integer :: unit,i,j,last
      call open_read(path,unit)
      call record(unit,line)
      call record(unit,line)
      computed=line=='aerodynamics blade_element'
      if (.not.computed .and. line/='aerodynamics given') call fail('unsupported aerodynamics in physics model')
      call keyed(unit,'outputs',count)
      if (count(1)<1 .or. count(1)>256 .or. count(1)/=aint(count(1))) call fail('invalid physics output count')
      m%ny=int(count(1))
      call keyed(unit,'step_range',v)
      m%dt=v(1); m%hmin=v(2); m%hmax=v(3)
      if (m%dt<=0 .or. m%hmin<=-1 .or. m%hmin>=m%hmax) call fail('invalid dt or stiffness range')
      call keyed(unit,'substeps',count)
      if (count(1)<1 .or. count(1)>1000 .or. count(1)/=aint(count(1))) call fail('invalid substep count')
      m%substeps=int(count(1))
      call keyed(unit,'rotor',v)
      if (any(v<=0)) call fail('invalid rotor constants')
      m%gear=v(1); m%efficiency=v(2); m%rotor_inertia=v(3)
      call keyed(unit,'shaft',v)
      if (v(1)<=0 .or. v(2)<0 .or. v(3)<0) call fail('invalid shaft constants')
      m%generator_inertia=v(1); m%shaft_stiffness=v(2); m%shaft_damping=v(3)
      call record(unit,line)
      if (index(line,'yaw free ')==1) then
         if (.not.computed) call fail('free yaw requires blade_element loads')
         call numbers(line(10:),yaw,.false.)
         if (yaw(1)<=0 .or. any(yaw([2,4,5])<0)) call fail('invalid yaw parameters')
         m%yaw_free=.true.
         m%nacelle=yaw(1); m%hub_mass=yaw(2); m%overhang=yaw(3)
         m%yaw_spring=yaw(4); m%yaw_damping=yaw(5)
         m%yaw_gain=yaw(6); m%yaw_start=yaw(7)
      else if (line/='yaw locked') then
         call fail('expected physics record: yaw locked or yaw free with seven parameters')
      endif
      ! An uncoupled shaft has neither stiffness nor damping.
      if (m%shaft_stiffness==0 .and. (.not.m%yaw_free .or. m%shaft_damping/=0)) call fail('invalid shaft constants')
      call keyed(unit,'attitude',v)
      m%tilt=v(1)*degree; m%cone=v(2)*degree; m%gravity=v(3)
      call keyed(unit,'start',v(:2))
      m%psi0=v(1)*degree; m%omega0=v(2)*6*degree
      allocate(m%output_name(m%ny),m%output_scale(m%ny),m%kind(m%ny),m%blade(m%ny),m%weight(nmode,m%ny))
      do i=1,m%ny
         call record(unit,line)
         if (fields(line,parts)/=size(parts)) call fail('invalid physics output')
         m%output_name(i)=parts(1); m%output_scale(i)=number(trim(parts(2)))
         if (.not.valid_name(parts(1)) .or. parts(1)=='Time' .or. m%output_scale(i)<=0) call fail('invalid output channel')
         if (any(m%output_name(:i-1)==parts(1))) call fail('duplicate output name')
         select case(parts(3))
         case('displacement'); m%kind(i)=out_displacement
         case('velocity');     m%kind(i)=out_velocity
         case('azimuth');      m%kind(i)=out_azimuth
         case('speed');        m%kind(i)=out_speed
         case('yaw');          m%kind(i)=out_yaw
         case('yaw_rate');     m%kind(i)=out_yaw_rate
         case('twist');        m%kind(i)=out_twist
         case('gen_speed');    m%kind(i)=out_gen_speed
         case('power');        m%kind(i)=out_power
         case('moment');       m%kind(i)=out_moment
         case('physical_moment'); m%kind(i)=out_physical_moment
         case default;         call fail('unknown physics output kind: '//trim(parts(3)))
         end select
         j=0
         if (verify(trim(parts(4)),'0123')==0) j=int(number(trim(parts(4))))
         moment=any(m%kind(i)==[out_moment,out_physical_moment])
         if ((moment .or. any(m%kind(i)==[out_displacement,out_velocity])) .and. (j<1 .or. j>nblade)) &
            call fail('invalid output blade')
         if (moment .and. .not.computed) call fail('a section moment needs computed aerodynamic loads')
         m%moments=m%moments .or. moment
         m%blade(i)=max(j,1)
         do j=1,nmode
            m%weight(j,i)=number(trim(parts(4+j)))
         end do
      end do
      call matrix(unit,'k0',m%k0)
      call matrix(unit,'kz',m%kz)
      call matrix(unit,'c0',m%c0)
      call matrix(unit,'cz',m%cz)
      call matrix(unit,'kt',m%kt)
      call matrix(unit,'kw',m%kw)
      call matrix(unit,'arm',m%arm)
      call matrix(unit,'part',m%part)
      do i=1,3
         do j=1,3
            call matrix(unit,'pair '//'xyz'(i:i)//'xyz'(j:j),m%pair(i,j,:,:))
         end do
      end do
      if (computed) then
         allocate(m%air)
         m%air%tilt=m%tilt
         m%air%spin=m%pair(2,1,:,:)-m%pair(1,2,:,:)
         call keyed(unit,'moment_station',count)
         if (count(1)<1 .or. count(1)>nstation .or. count(1)/=aint(count(1))) call fail('invalid moment station')
         m%air%station=int(count(1))
         call load_aero(unit,m%air%aero)
         call record(unit,line)
         if (line/='blade') call fail('expected physics record: blade')
         do i=1,size(blade_sizes)
            last=sum(blade_sizes(:i))
            do j=last-blade_sizes(i)+1,last,10
               call vector(unit,values(j:min(j+9,last)))
            end do
         end do
         call make_blade(values,m%tilt,m%cone,m%gravity,m%air%spin,m%air%blade,line,m%overhang,m%mass_moments)
         if (line/='') call fail(line)
      endif
      call finish_file(unit)
   end subroutine

   ! Aerodynamic nodes, then one polynomial of Cl, Cd and Cm per airfoil and interval of the angle.
   subroutine load_aero(unit,a)
      integer, intent(in) :: unit
      type(AeroModel), intent(out) :: a
      real(wp) :: head(5),row(7),row12(12)
      integer :: i,j,foils,knots
      call keyed(unit,'aero',head)
      if (any(head(4:)/=aint(head(4:))) .or. head(4)<1 .or. head(4)>100 .or. head(5)<2 .or. head(5)>10000) &
         call fail('invalid airfoil dimensions')
      a%hub=head(1); a%tip=head(2); a%rho=head(3)
      foils=int(head(4)); knots=int(head(5))
      do i=1,naero
         call vector(unit,row)
         if (row(4)/=aint(row(4)) .or. row(4)<1 .or. row(4)>foils) call fail('invalid airfoil number')
         a%radius(i)=row(1); a%chord(i)=row(2); a%twist(i)=row(3); a%foil(i)=int(row(4)); a%offset(:,i)=row(5:)
      end do
      if (a%hub<=0 .or. a%tip<=a%hub .or. a%rho<=0 .or. any(a%chord<=0)) call fail('invalid aerodynamic nodes')
      allocate(a%knots(knots),a%coeff(4,3,knots-1,foils))
      call vector(unit,a%knots)
      if (any(a%knots(2:)<=a%knots(:knots-1))) call fail('airfoil angles must increase')
      do j=1,foils
         do i=1,knots-1
            call vector(unit,row12)
            a%coeff(:,:,i,j)=reshape(row12,[4,3])
         end do
      end do
   end subroutine

   ! Quantities of RotorInput in their order. The last two exist for a prescribed rotor.
   function physics_drivers() result(names)
      character(48) :: names(9+nblade*nmode)
      integer :: b,k
      do b=1,nblade
         write(names(b),'(a,i0,a)') 'PitchB',b,'_deg'
         write(names(4+b),'(a,i0,a)') 'AeroTqB',b,'_kNm'
         do k=1,nmode
            write(names(7+(b-1)*nmode+k),'(a,i0,a,i0)') 'AeroB',b,'Mode',k
         end do
      end do
      names(4)='GenTq_kNm'
      names(8+nblade*nmode)='Azimuth_deg'
      names(9+nblade*nmode)='RotSpeed_rpm'
   end function

   ! Positions of the driver columns among these quantities. Computed loads have no columns.
   function driver_columns(computed) result(ids)
      logical, intent(in) :: computed
      integer, allocatable :: ids(:)
      integer :: i
      ids=[(i,i=1,9+nblade*nmode)]
      if (computed) ids=[ids(:4),ids(8+nblade*nmode:)]
   end function

   ! Factors from driver columns to the SI quantities of RotorInput.
   function driver_units() result(c)
      real(wp) :: c(9+nblade*nmode)
      real(wp), parameter :: degree=acos(-1._wp)/180
      c=1
      c(:3)=degree
      c(4:7)=1000
      c(8+nblade*nmode)=degree
      c(9+nblade*nmode)=6*degree
   end function

   ! Inputs of table row i.
   type(RotorInput) function unpack(m,t,i) result(u)
      type(RotorModel), intent(in) :: m
      type(Table), intent(in) :: t
      integer, intent(in) :: i
      real(wp) :: v(9+nblade*nmode)
      integer, allocatable :: ids(:)
      ids=driver_columns(allocated(m%air))
      v=0
      v(ids(:size(t%name)-1))=t%data(2:,i)
      v=v*driver_units()
      u%pitch=v(1:3)
      u%generator=v(4)
      u%torque=v(5:7)
      u%force=reshape(v(8:7+nblade*nmode),[nmode,nblade])
      u%psi=v(8+nblade*nmode)
      u%omega=v(9+nblade*nmode)
      u%time=t%data(1,i)
   end function

   ! Transpose of unpack, added to the cotangents g of the driver columns.
   subroutine add_cotangent(m,u,g)
      type(RotorModel), intent(in) :: m
      type(RotorInput), intent(in) :: u
      real(wp), intent(inout) :: g(:)
      real(wp) :: v(9+nblade*nmode)
      integer, allocatable :: ids(:)
      ids=driver_columns(allocated(m%air))
      v=[u%pitch,u%generator,u%torque,reshape(u%force,[nmode*nblade]),u%psi,u%omega]*driver_units()
      g=g+v(ids(:size(g)))
   end subroutine

   ! Inputs at sample i with the rates of the interval that ends there, or that starts at sample 1.
   type(RotorInput) function sampled(m,t,i) result(u)
      type(RotorModel), intent(in) :: m
      type(Table), intent(in) :: t
      integer, intent(in) :: i
      integer :: k
      k=max(i,2)
      if (size(t%data,2)==1) then
         u=unpack(m,t,1)
      else
         u=between(unpack(m,t,k-1),unpack(m,t,k),merge(0._wp,1._wp,i==1),m%dt)
      endif
   end function

   subroutine check_physics_drivers(m,t)
      type(RotorModel), intent(in) :: m
      type(Table), intent(in) :: t
      character(48) :: names(9+nblade*nmode)
      integer, allocatable :: ids(:)
      integer :: cols,n
      names=physics_drivers()
      ids=driver_columns(allocated(m%air))
      cols=size(t%name)-1
      if (cols/=size(ids) .and. cols/=size(ids)-2) call fail('unexpected driver count')
      if (any(t%name(2:)/=names(ids(:cols)))) call fail('driver names/order differ from model')
      n=size(t%data,2)
      if (any(abs(t%data(1,2:n)-t%data(1,1:n-1)-m%dt)>1.e-6_wp*m%dt)) call fail('time step differs from model')
   end subroutine

   subroutine check_step(time,message)
      real(wp), intent(in) :: time
      character(*), intent(in) :: message
      character(300) :: text
      if (message=='') return
      write(text,'(a,f0.4,a)') 'time ',time,' s: '//trim(message)
      call fail(text)
   end subroutine

   subroutine physics_state_records(u,x)
      integer, intent(in) :: u
      type(RotorState), intent(in) :: x
      integer :: b
      write(u,'(a)') 'FASTFARM_PHYSICS_STATE_4'
      write(u,'(*(es24.16e3,1x))') x%psi,x%omega,x%twist,x%gen_speed,x%yaw,x%rate_y,x%cmd
      do b=1,nblade
         write(u,'(*(es24.16e3,1x))') x%q(:,b)
         write(u,'(*(es24.16e3,1x))') x%v(:,b)
      end do
   end subroutine

   subroutine load_physics_state(path,x)
      character(*), intent(in) :: path
      type(RotorState), intent(out) :: x
      character(100) :: header
      real(wp) :: rotor(7)
      integer :: u,b
      call open_read(path,u)
      call record(u,header)
      select case (header)
      case ('FASTFARM_PHYSICS_STATE_1')
         call unsupported(header,'missing shaft states, regenerate the state')
      case ('FASTFARM_PHYSICS_STATE_2')
         call unsupported(header,'missing edge mode 2, regenerate the state')
      case ('FASTFARM_PHYSICS_STATE_3')
         call unsupported(header,'missing yaw states, regenerate the state with version 4 state mode')
      case ('FASTFARM_PHYSICS_ADJOINT_3')
         call unsupported(header,'missing yaw gradients, rerun adjoint with a version 4 model')
      case ('FASTFARM_PHYSICS_STATE_4')
         continue
      case default
         call fail('invalid initial state')
      end select
      call vector(u,rotor)
      x%psi=rotor(1); x%omega=rotor(2); x%twist=rotor(3); x%gen_speed=rotor(4)
      x%yaw=rotor(5); x%rate_y=rotor(6); x%cmd=rotor(7)
      do b=1,nblade
         call vector(u,x%q(:,b))
         call vector(u,x%v(:,b))
      end do
      call finish_file(u)
   end subroutine

   ! States at every driver row, with outputs and their directional derivatives.
   subroutine simulate_physics(p,h,dh,x,y,dy,last)
      class(PhysicsResponse), intent(in) :: p
      real(wp), intent(in) :: h,dh
      type(RotorState), allocatable, intent(out) :: x(:)
      real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      type(RotorState), intent(out) :: last
      type(RotorState) :: dx
      type(RotorInput) :: a,da,b,db
      type(AirLoads) :: air,dair
      character(200) :: message
      integer :: i,n
      n=size(p%u%data,2)
      allocate(x(n),y(p%m%ny,n),dy(p%m%ny,n))
      last=p%x0; dx=p%dx0
      do i=1,n
         b=unpack(p%m,p%u,i); db=unpack(p%m,p%du,i)
         if (i>1) then
            call advance_interval(p%m,h,dh,a,da,b,db,last,dx,message)
            call check_step(b%time,message)
         else
            if (p%m%prescribed) then
               last%psi=b%psi; last%omega=b%omega
               dx%psi=db%psi; dx%omega=db%omega
            endif
            if (p%static) call static_start(p%m,h,dh,b,db,last,dx)
         endif
         if (.not.all(ieee_is_finite([last%twist,last%gen_speed,dx%twist,dx%gen_speed]))) call fail('nonfinite shaft state')
         if (.not.all(ieee_is_finite([last%yaw,last%rate_y,last%cmd,dx%yaw,dx%rate_y,dx%cmd]))) call fail('nonfinite yaw state')
         if (p%m%moments) then
            call sample_loads(p%m,h,dh,sampled(p%m,p%u,i),sampled(p%m,p%du,i),last,dx,air,dair,message)
            call check_step(b%time,message)
         endif
         call observe_rotor(p%m,b,db,last,dx,air,dair,y(:,i),dy(:,i))
         x(i)=last
         a=b; da=db
      end do
      if (.not.all(ieee_is_finite(y)) .or. .not.all(ieee_is_finite(dy))) call fail('nonfinite prediction or tangent')
   end subroutine

   subroutine run_physics(self,h,dh,y,dy)
      class(PhysicsResponse), intent(in) :: self
      real(wp), intent(in) :: h,dh
      real(wp), allocatable, intent(out) :: y(:,:),dy(:,:)
      type(RotorState), allocatable :: x(:)
      type(RotorState) :: last
      call simulate_physics(self,h,dh,x,y,dy,last)
   end subroutine

   ! One reverse sweep covers stiffness, every driver sample and the initial state.
   subroutine physics_adjoint(p,h,cot,path,gradient_path,gradient)
      type(WindSection), optional, intent(inout) :: gradient
      type(PhysicsResponse), intent(in) :: p
      real(wp), intent(in) :: h
      type(Table), intent(in) :: cot
      character(*), intent(in) :: path,gradient_path
      type(RotorState), allocatable :: x(:)
      type(RotorState) :: last,lambda
      type(RotorInput) :: here,before,bar,earlier,later,sample
      real(wp), allocatable :: y(:,:),dy(:,:),gu(:,:)
      real(wp) :: seed(p%m%ny),gh,momentbar(2,nblade)
      character(200) :: message
      integer :: ids(size(cot%name)-1),i,j,k,n,cols,out,wind_out
      call same_times(p%u,cot,p%dt)
      call channel_indices(p%output_name,cot,ids)
      call simulate_physics(p,h,0._wp,x,y,dy,last)
      n=size(x); cols=size(p%u%name)-1
      allocate(gu(cols,n))
      gh=0; gu=0
      do i=n,1,-1
         bar=RotorInput()
         seed=0
         seed(ids)=cot%data(2:,i)
         momentbar=0
         here=unpack(p%m,p%u,i)
         call reverse_observe(p%m,here,x(i),seed,lambda,momentbar,bar)
         if (p%m%moments) then
            sample=RotorInput()
            call reverse_sample(p%m,h,sampled(p%m,p%u,i),x(i),momentbar,lambda,gh,sample,message,gradient)
            call check_step(here%time,message)
            k=max(i,2)
            if (n==1) then
               call add_cotangent(p%m,sample,gu(:,1))
            else
               earlier=RotorInput(); later=RotorInput()
               call scatter(sample,merge(0._wp,1._wp,i==1),p%m%dt,earlier,later)
               call add_cotangent(p%m,earlier,gu(:,k-1))
               call add_cotangent(p%m,later,gu(:,k))
            endif
         endif
         if (i>1) then
            before=unpack(p%m,p%u,i-1)
            earlier=RotorInput()
            call reverse_interval(p%m,h,before,here,x(i-1),lambda,gh,earlier,bar,message,gradient)
            call check_step(here%time,message)
            call add_cotangent(p%m,earlier,gu(:,i-1))
         else
            if (p%static) call reverse_start(p%m,h,here,x(1),lambda,gh,bar)
            if (p%m%prescribed) then
               bar%psi=bar%psi+lambda%psi; bar%omega=bar%omega+lambda%omega
               lambda%psi=0; lambda%omega=0
            endif
         endif
         call add_cotangent(p%m,bar,gu(:,i))
      end do
      if (.not.ieee_is_finite(gh) .or. .not.all(ieee_is_finite(gu))) call fail('nonfinite adjoint')
      if (.not.all(ieee_is_finite([lambda%psi,lambda%omega,lambda%twist,lambda%gen_speed, &
                                  lambda%yaw,lambda%rate_y,lambda%cmd,lambda%q,lambda%v]))) call fail('nonfinite state adjoint')
      if (present(gradient)) then
         call open_new(gradient_path,wind_out)
         call open_new(path,out,wind_out)
         call write_wind_gradient(wind_out,gradient)
         close(wind_out)
      else
         call open_new(path,out)
      endif
      write(out,'(a)') 'FASTFARM_PHYSICS_ADJOINT_4'
      write(out,'(a,1x,es24.16e3)') 'd_stiffness',gh
      write(out,'(i0)') n
      write(out,'(a)',advance='no') 'Time'
      do j=1,cols
         write(out,'(1x,a)',advance='no') trim(p%u%name(j+1))
      end do
      write(out,'()')
      do i=1,n
         write(out,'(*(es24.16e3,1x))') p%u%data(1,i),gu(:,i)
      end do
      call physics_state_records(out,lambda)
      close(out)
   end subroutine

   subroutine physics_cli(mode,n,required,wind,wind_derivative)
      character(*), intent(in) :: mode,wind,wind_derivative
      type(WindSection), allocatable :: gradient
      integer, intent(in) :: n,required
      type(PhysicsResponse) :: p
      type(RotorState), allocatable :: x(:)
      type(RotorState) :: last
      type(Table) :: obs
      character(:), allocatable :: outfile
      character(200) :: message
      real(wp), parameter :: degree=acos(-1._wp)/180
      real(wp) :: h,dh
      real(wp), allocatable :: y(:,:),dy(:,:)
      integer :: unit,i,azimuth
      if (mode=='basis') call fail('basis needs a modal model')
      call load_physics(arg(3),p%m)
      if (allocated(p%m%air)) then
         if (wind=='') call fail('this model computes its loads and needs --wind SECTION')
         call read_wind_section(wind,p%m%air%wind,message)
         if (message/='') call fail(message)
         if (wind_derivative/='') then
            if (mode=='tangent') then
               allocate(p%m%air%direction)
               call read_wind_section(wind_derivative,p%m%air%direction,message)
               if (message/='') call fail(message)
               if (.not.same_grid(p%m%air%wind,p%m%air%direction)) call fail('wind direction grid differs from section')
            else
               allocate(gradient)
               call zero_wind(p%m%air%wind,gradient)
               p%m%air%wind_adjoint=.true.
            endif
         endif
      else if (wind/='') then
         call fail('this model takes given loads, not --wind')
      endif
      h=number(arg(4))
      if (h<p%m%hmin .or. h>p%m%hmax) call fail('stiffness outside model range')
      call load_table(arg(5),.false.,p%u)
      call check_physics_drivers(p%m,p%u)
      p%m%prescribed=p%u%name(size(p%u%name))=='RotSpeed_rpm'
      p%static=n==required
      p%x0%psi=p%m%psi0; p%x0%omega=p%m%omega0
      if (n>=required+1) call load_physics_state(arg(required+1),p%x0)
      if (n>=required+2) call load_physics_state(arg(required+2),p%dx0)
      if (.not.p%m%yaw_free) then
         if (any([p%x0%yaw,p%x0%rate_y,p%x0%cmd,p%dx0%yaw,p%dx0%rate_y,p%dx0%cmd]/=0)) &
            call fail('locked yaw requires zero yaw states and directions')
      endif
      if (p%m%prescribed) then
         ! Azimuth may wrap at 360 deg. Interpolation needs a continuous angle, which starts on the
         ! turn of the initial state.
         azimuth=size(p%u%name)-1
         associate(psi=>p%u%data(azimuth,:))
            if (.not.p%static) psi(1)=psi(1)-360*anint((psi(1)-p%x0%psi/degree)/360)
            do i=2,size(psi)
               psi(i)=psi(i)-360*anint((psi(i)-psi(i-1))/360)
            end do
         end associate
      endif
      p%dt=p%m%dt; p%hmin=p%m%hmin; p%hmax=p%m%hmax
      p%output_name=p%m%output_name; p%output_scale=p%m%output_scale
      outfile=arg(6)
      dh=1
      if (mode=='tangent') then
         dh=number(arg(7))
         call load_table(arg(8),.false.,p%du)
         call check_physics_drivers(p%m,p%du)
         if (size(p%du%name)/=size(p%u%name)) call fail('driver directions need the driver columns')
         call same_times(p%u,p%du,p%dt)
      else
         p%du=p%u
         p%du%data(2:,:)=0
      endif
      select case(mode)
      case('adjoint')
         call load_table(arg(7),.false.,obs)
         call physics_adjoint(p,h,obs,outfile,wind_derivative,gradient)
      case('infer','infer-delta')
         call load_table(arg(7),.true.,obs)
         call estimate(p,h,obs,mode=='infer-delta',outfile)
      case default
         call simulate_physics(p,h,dh,x,y,dy,last)
         if (mode=='state') then
            call open_new(outfile,unit)
            call physics_state_records(unit,last)
            close(unit)
         else
            call write_series(outfile,p%output_name,p%u,y,dy,.false.)
         endif
      end select
   end subroutine

   subroutine world_model_cli()
      type(ModalModel) :: m
      type(ModeState) :: x0(2),dx0(2),last(2)
      type(Table) :: u,du,obs
      type(ModalResponse) :: response
      character(:), allocatable :: mode,outfile,wind,wind_derivative
      real(wp) :: h,dh
      real(wp), allocatable :: y(:,:),dy(:,:)
      integer :: n,required,b,i
      n=command_argument_count()
      if (n<2) call fail('use --world-model help for usage')
      mode=arg(2)
      wind_derivative=''
      if (n>3 .and. index(arg(n),'--')/=1) then
         if ((arg(n-1)=='--wind-direction'.and.mode=='tangent').or. &
             (arg(n-1)=='--wind-gradient'.and.mode=='adjoint')) then
            wind_derivative=arg(n)
            n=n-2
         endif
      endif
      wind=''
      if (n>3 .and. index(arg(n),'--')/=1) then
         if (arg(n-1)=='--wind') then
            wind=arg(n)
            n=n-2
         endif
      endif
      do i=n,3,-1
         if (index(arg(i),'--')==1) call fail('unexpected option: '//arg(i))
      end do
      if (wind_derivative/=''.and.wind=='') call fail('wind derivatives need --wind SECTION')
      if (mode=='help' .or. mode=='-h' .or. mode=='--help') then
         write(*,'(a)') 'FAST.Farm --world-model MODE MODEL H DRIVERS OUTPUT [arguments]'
         write(*,'(a)') '  rollout | basis | state    [INITIAL_STATE]'
         write(*,'(a)') '  tangent                   DH DRIVER_DIRECTIONS [INITIAL_STATE [STATE_DIRECTION]]'
         write(*,'(a)') '  adjoint                   OUTPUT_COTANGENTS [INITIAL_STATE]'
         write(*,'(a)') '  infer | infer-delta       OBSERVATIONS [INITIAL_STATE]'
         write(*,'(a)') 'A physics model that computes its aerodynamic loads also needs --wind SECTION at the end.'
         write(*,'(a)') 'After --wind SECTION, tangent accepts --wind-direction FILE and adjoint --wind-gradient FILE.'
         write(*,'(a)') 'The first line of MODEL selects the modal or the physics model. basis needs a modal model.'
         return
      endif
      select case(mode)
      case('basis','rollout','state')
         required=6
      case('infer','infer-delta','adjoint')
         required=7
      case('tangent')
         required=8
      case default
         call fail('unknown mode: '//mode)
      end select
      if (n<required .or. n>required+merge(2,1,mode=='tangent')) call fail('wrong argument count; see --world-model help')
      if (is_physics(arg(3))) then
         call physics_cli(mode,n,required,wind,wind_derivative)
         return
      endif
      if (wind/='') call fail('a modal model takes no --wind')
      call load_model(arg(3),m)
      if (mode/='basis' .and. m%ny==0) call fail('model has no calibrated output channels')
      h=number(arg(4))
      if (h<m%hmin .or. h>m%hmax) call fail('stiffness outside calibrated range')
      call load_table(arg(5),.false.,u)
      call drivers(m,u)
      outfile=arg(6)
      dh=1
      if (mode=='tangent') then
         dh=number(arg(7))
         call load_table(arg(8),.false.,du)
         call drivers(m,du)
         call same_times(u,du,m%dt)
      else
         du=u
         du%data(2:,:)=0
      endif
      do b=1,2
         call initialize_state(m,x0(b))
         call initialize_state(m,dx0(b))
      end do
      if (n>=required+1) call load_state(arg(required+1),m,x0)
      if (n>=required+2) call load_state(arg(required+2),m,dx0)
      if (mode=='adjoint') then
         call load_table(arg(7),.false.,obs)
         call adjoint(m,h,u,du,x0,dx0,obs,outfile)
         return
      endif
      if (mode=='infer' .or. mode=='infer-delta') then
         call load_table(arg(7),.true.,obs)
         response=ModalResponse(m%dt,m%hmin,m%hmax,m%output_name,m%output_scale,u,du,m,x0,dx0)
         call estimate(response,h,obs,mode=='infer-delta',outfile)
         return
      endif
      call simulate(m,h,dh,u,du,x0,dx0,mode=='basis',y,dy,last)
      if (mode=='state') then
         call save_state(outfile,m,last)
      else
         call write_series(outfile,m%output_name,u,y,dy,mode=='basis')
      endif
   end subroutine
end module
